import pytest

from pubmlp.config import Config
from pubmlp.audit import (
    AuditTrail, interpret_kappa, summarize_human_decisions,
    generate_coding_report, coding_report_fields,
    record_decisions, reviewer_agreement, screening_counts, final_decisions, screening_totals,
    exclusion_reason_counts,
)


class TestAuditTrail:
    def test_log_and_retrieve(self):
        trail = AuditTrail()
        trail.log_decision('r1', 1, 0.9)
        trail.log_decision('r2', 0, 0.2)
        df = trail.to_dataframe()
        assert len(df) == 2
        assert set(df.columns) >= {'record_id', 'model_prediction', 'model_probability'}

    def test_log_batch(self):
        trail = AuditTrail()
        trail.log_batch(['a', 'b', 'c'], [1, 0, 1], [0.8, 0.3, 0.7])
        assert len(trail.entries) == 3

    def test_disagreements(self):
        trail = AuditTrail()
        trail.log_decision('r1', 1, 0.9)
        trail.log_decision('r2', 0, 0.2)
        trail.update_human_label('r1', 0, reviewer_id='rev1', notes='wrong')
        trail.update_human_label('r2', 0)
        disagreements = trail.get_disagreements()
        assert len(disagreements) == 1
        assert disagreements[0].record_id == 'r1'

    def test_kappa_undefined_when_one_class_observed(self):
        trail = AuditTrail()
        for i in range(10):
            trail.log_decision(str(i), 1, 0.9)
            trail.update_human_label(str(i), 1)
        agreement = trail.calculate_agreement()
        assert agreement['total'] == 10
        assert agreement['agreed'] == 10
        assert agreement['kappa'] is None

    def test_kappa_computed_when_both_classes_observed(self):
        trail = AuditTrail()
        for i, (pred, human) in enumerate([(1, 1), (1, 0), (0, 0), (0, 1)]):
            trail.log_decision(str(i), pred, 0.5)
            trail.update_human_label(str(i), human)
        assert trail.calculate_agreement()['kappa'] == 0.0

    def test_model_rater_excluded_from_human_counts(self):
        trail = AuditTrail()
        trail.log_batch(['r1', 'r2'], [1, 1], [0.9, 0.8])
        trail.update_human_label('r1', 1, reviewer_id='coder_1')
        trail.update_human_label('r1', 1, reviewer_id='llm', rater_type='model')
        trail.update_human_label('r2', 0, reviewer_id='llm', rater_type='model')
        selection = generate_coding_report(trail, config=Config())['process']
        assert selection['records_human_reviewed'] == 1
        assert selection['reviewers'] == ['coder_1']
        assert selection['model_raters'] == ['llm']
        assert selection['independent_screening'] is False
        assert summarize_human_decisions(trail)['human_reviewed'] == 1

    def test_serialization_roundtrip(self):
        trail = AuditTrail()
        trail.log_decision('r1', 1, 0.8)
        trail.update_human_label('r1', 0)
        restored = AuditTrail.from_dict(trail.to_dict())
        assert len(restored.entries) == 1
        assert restored.entries[0].human_label == 0


class TestInterpretKappa:
    @pytest.mark.parametrize('kappa,expected', [
        (-0.1, 'poor'), (0.1, 'slight'), (0.3, 'fair'),
        (0.5, 'moderate'), (0.7, 'substantial'), (0.9, 'almost perfect'),
    ])
    def test_scale(self, kappa, expected):
        assert interpret_kappa(kappa) == expected


class TestSummarizeHumanDecisions:
    def test_counts(self):
        trail = AuditTrail()
        trail.log_batch(['a', 'b', 'c'], [1, 0, 1], [0.8, 0.2, 0.5])
        trail.update_human_label('a', 0)
        summary = summarize_human_decisions(trail)
        assert summary['total'] == 3
        assert summary['included'] == 2
        assert summary['excluded'] == 1
        assert summary['human_reviewed'] == 1
        assert summary['human_overrides'] == 1


class TestPrismaReport:
    def test_report_keys(self):
        trail = AuditTrail()
        trail.log_decision('r1', 1, 0.9)
        report = generate_coding_report(trail)
        assert set(report.keys()) == {'process', 'stage', 'human_oversight',
                                      'coded_volume', 'decision_counts', 'agreement'}

    def test_all_prisma_items_documented(self):
        assert set(coding_report_fields.keys()) == {'process', 'stage', 'human_oversight',
                                      'coded_volume', 'decision_counts', 'agreement'}


class TestDualScreening:
    def test_second_reviewer_appends(self):
        trail = AuditTrail()
        trail.log_batch(['r1'], [1], [0.9], phase='active')
        trail.update_human_label('r1', 1, reviewer_id='a')
        trail.update_human_label('r1', 0, reviewer_id='b')
        assert len(trail.entries) == 2
        assert {e.reviewer_id for e in trail.entries} == {'a', 'b'}

    def test_process_is_audit_derived(self):
        trail = AuditTrail()
        trail.log_batch(['r1', 'r2'], [1, 0], [0.9, 0.1], phase='active')
        trail.update_human_label('r1', 1, reviewer_id='a')
        trail.update_human_label('r1', 1, reviewer_id='b')
        selection = generate_coding_report(trail, config=Config())['process']
        assert selection['records_logged'] == 2
        assert selection['records_human_reviewed'] == 1
        assert selection['proportion_human_reviewed'] == 0.5
        assert selection['reviewers_per_record_max'] == 2
        assert selection['independent_screening'] is True
        assert selection['tool_version']
        assert selection['model_checkpoint']

    def test_reload_preserves_labels_and_timestamps(self, tmp_path):
        trail = AuditTrail()
        trail.log_batch(['r1', 'r2'], [1, 0], [0.9, 0.1])
        trail.update_human_label('r1', 0, reviewer_id='a')
        path = tmp_path / 'trail.csv'
        trail.export_csv(path)
        back = AuditTrail.from_csv(path)
        assert len(back.entries) == 2
        assert back.entries[0].human_label == 0
        assert back.entries[1].human_label is None
        assert back.entries[0].timestamp == trail.entries[0].timestamp

    def test_agreement_count_is_exact(self):
        trail = AuditTrail()
        trail.log_batch(['a', 'b', 'c'], [1, 1, 1], [0.9, 0.9, 0.9])
        for rid, label in (('a', 1), ('b', 1), ('c', 0)):
            trail.update_human_label(rid, label, reviewer_id='r')
        result = trail.calculate_agreement()
        assert result == {'total': 3, 'agreed': 2, 'disagreed': 1, 'kappa': result['kappa']}


class TestScreeningCounts:
    def build(self):
        trail = AuditTrail()
        trail.log_batch(['r1', 'r2', 'r3', 'r4', 'r5', 'r6'], [1, 0, 0, 1, 0, 1], [0.9, 0.1, 0.2, 0.8, 0.3, 0.7])
        trail.log_batch(['r1', 'r4'], [None, None], [None, None], phase='full text')
        trail.update_human_label('r1', 1, reviewer_id='a', phase='screening')
        trail.update_human_label('r1', 1, reviewer_id='b', phase='screening')
        trail.update_human_label('r2', 0, reviewer_id='a', phase='screening', exclusion_reason='wrong design')
        trail.update_human_label('r2', 0, reviewer_id='b', phase='screening', exclusion_reason='wrong design')
        trail.update_human_label('r3', 0, reviewer_id='a', phase='screening', exclusion_reason='wrong design')
        trail.update_human_label('r3', 0, reviewer_id='b', phase='screening', exclusion_reason='wrong population')
        trail.update_human_label('r4', 1, reviewer_id='a', phase='screening')
        trail.update_human_label('r4', 0, reviewer_id='b', phase='screening', exclusion_reason='wrong outcome')
        trail.update_human_label('r5', 0, reviewer_id='a', phase='screening')
        trail.update_human_label('r6', 0, reviewer_id='llm', phase='screening', rater_type='model', exclusion_reason='wrong design')
        return trail

    def test_counts_by_phase(self):
        counts = screening_counts(self.build()).set_index('phase')
        assert list(counts.columns) == ['records', 'included', 'excluded', 'conflict', 'undecided']
        assert counts.loc['screening'].to_dict() == {
            'records': 6, 'included': 1, 'excluded': 3, 'conflict': 1, 'undecided': 1}
        assert counts.loc['full text'].to_dict() == {
            'records': 2, 'included': 0, 'excluded': 0, 'conflict': 0, 'undecided': 2}

    def test_reasons_sum_to_excluded(self):
        trail = self.build()
        reasons = exclusion_reason_counts(trail)
        assert dict(zip(reasons['exclusion_reason'], reasons['records'])) == {
            'wrong design': 1, 'reasons differ': 1, 'not recorded': 1}
        counts = screening_counts(trail).set_index('phase')
        assert reasons['records'].sum() == counts.loc['screening', 'excluded']

    def test_reason_only_on_excluded_records(self):
        decisions = record_decisions(self.build()).set_index(['phase', 'record_id'])
        assert decisions.loc[('screening', 'r2'), 'exclusion_reason'] == 'wrong design'
        assert decisions.loc[('screening', 'r4'), 'decision'] == 'conflict'
        assert decisions['exclusion_reason'].notna().sum() == 3

    def test_include_with_reason_is_refused(self):
        trail = AuditTrail()
        trail.log_decision('r1', 1, 0.9)
        with pytest.raises(ValueError):
            trail.update_human_label('r1', 1, exclusion_reason='wrong design')

    def test_reason_cleared_when_decision_changes(self):
        trail = AuditTrail()
        trail.log_decision('r1', 0, 0.1)
        trail.update_human_label('r1', 0, reviewer_id='a', exclusion_reason='wrong design')
        trail.update_human_label('r1', 0, reviewer_id='a')
        assert trail.entries[0].exclusion_reason == 'wrong design'
        trail.update_human_label('r1', 1, reviewer_id='a')
        assert trail.entries[0].exclusion_reason is None
        trail.update_human_label('r1', 0, reviewer_id='a', exclusion_reason='wrong outcome')
        trail.clear_human_label('r1', reviewer_id='a')
        assert trail.entries[0].exclusion_reason is None

    def test_reason_survives_csv_and_old_files_load(self, tmp_path):
        trail = self.build()
        path = tmp_path / 'trail.csv'
        trail.export_csv(path)
        back = AuditTrail.from_csv(path)
        assert screening_counts(back).equals(screening_counts(trail))
        assert exclusion_reason_counts(back).equals(exclusion_reason_counts(trail))
        old = tmp_path / 'old.csv'
        trail.to_dataframe().drop(columns='exclusion_reason').to_csv(old, index=False)
        assert {e.exclusion_reason for e in AuditTrail.from_csv(old).entries} == {None}

    def test_decision_stays_in_its_phase(self):
        trail = self.build()
        trail.update_human_label('r1', 0, reviewer_id='a', phase='full text', exclusion_reason='no data')
        counts = screening_counts(trail).set_index('phase')
        assert counts.loc['full text'].to_dict() == {
            'records': 2, 'included': 0, 'excluded': 1, 'conflict': 0, 'undecided': 1}
        assert counts.loc['screening', 'included'] == 1
        trail.clear_human_label('r1', reviewer_id='a', phase='full text')
        assert screening_counts(trail).set_index('phase').loc['full text', 'undecided'] == 2
        assert screening_counts(trail).set_index('phase').loc['screening', 'included'] == 1

    def test_empty_trail(self):
        assert screening_counts(AuditTrail()).empty
        assert exclusion_reason_counts(AuditTrail()).empty
        assert screening_totals(AuditTrail()).iloc[0].to_dict() == {
            'records': 0, 'included': 0, 'excluded': 0, 'conflict': 0, 'undecided': 0}

    def test_totals_count_each_record_once(self):
        trail = AuditTrail()
        trail.log_batch(['r1', 'r2'], [0, 1], [0.2, 0.9], phase='random')
        trail.log_batch(['r3', 'r4'], [0, 0], [0.1, 0.3], phase='active')
        trail.log_batch(['r3', 'r4'], [0, 0], [0.4, 0.2], phase='quality_check')
        trail.update_human_label('r1', 0, reviewer_id='a', phase='random')
        trail.update_human_label('r2', 1, reviewer_id='a', phase='random')
        trail.update_human_label('r3', 0, reviewer_id='a', phase='active')
        trail.update_human_label('r4', 0, reviewer_id='a', phase='active')
        trail.update_human_label('r3', 1, reviewer_id='b', phase='quality_check')
        trail.update_human_label('r4', 0, reviewer_id='b', phase='quality_check')
        assert screening_counts(trail)['records'].sum() == 6
        assert screening_totals(trail).iloc[0].to_dict() == {
            'records': 4, 'included': 2, 'excluded': 2, 'conflict': 0, 'undecided': 0}

    def test_totals_keep_decision_while_recheck_is_pending(self):
        trail = AuditTrail()
        trail.log_batch(['r1', 'r2'], [0, 0], [0.1, 0.2], phase='active')
        trail.update_human_label('r1', 0, reviewer_id='a', phase='active')
        trail.log_batch(['r1'], [0], [0.3], phase='quality_check')
        assert screening_totals(trail).iloc[0].to_dict() == {
            'records': 2, 'included': 0, 'excluded': 1, 'conflict': 0, 'undecided': 1}


    def test_reasons_follow_final_decision(self):
        trail = AuditTrail()
        trail.log_batch(['r1', 'r2', 'r3'], [0, 0, 0], [0.1, 0.2, 0.3], phase='active')
        trail.update_human_label('r1', 0, reviewer_id='a', phase='active', exclusion_reason='wrong design')
        trail.update_human_label('r2', 0, reviewer_id='a', phase='active', exclusion_reason='wrong outcome')
        trail.update_human_label('r3', 0, reviewer_id='a', phase='active', exclusion_reason='wrong outcome')
        trail.log_batch(['r1', 'r2', 'r3'], [0, 0, 0], [0.1, 0.2, 0.3], phase='quality_check')
        trail.update_human_label('r1', 1, reviewer_id='b', phase='quality_check')
        trail.update_human_label('r2', 0, reviewer_id='b', phase='quality_check', exclusion_reason='no data')
        final = final_decisions(trail).set_index('record_id')
        assert final['decision'].to_dict() == {'r1': 'included', 'r2': 'excluded', 'r3': 'excluded'}
        assert final['phase'].to_dict() == {'r1': 'quality_check', 'r2': 'quality_check', 'r3': 'active'}
        reasons = exclusion_reason_counts(trail)
        assert reasons.to_dict('records') == [
            {'phase': 'active', 'exclusion_reason': 'wrong outcome', 'records': 1},
            {'phase': 'quality_check', 'exclusion_reason': 'no data', 'records': 1}]
        assert reasons['records'].sum() == screening_totals(trail).loc[0, 'excluded']


def test_reviewer_agreement_and_consensus():
    trail = AuditTrail()
    for record_id in ['a', 'b', 'c', 'd']:
        trail.log_decision(record_id, None, None, phase='random')
    for record_id, first, second in [('a', 1, 1), ('b', 0, 0), ('c', 1, 0), ('d', 0, 0)]:
        trail.update_human_label(record_id, first, reviewer_id='R1')
        trail.update_human_label(record_id, second, reviewer_id='R2')
    agreement = reviewer_agreement(trail)
    assert agreement[['phase', 'reviewers', 'records', 'agreement']].values.tolist() == [
        ['random', 'R1 + R2', 4, 75.0]]
    assert agreement['kappa'].iloc[0] == pytest.approx(0.5)
    assert screening_totals(trail)['conflict'].iloc[0] == 1
    trail.update_human_label('c', 0, reviewer_id='R3', rater_type='consensus',
                             exclusion_reason='no data')
    decisions = record_decisions(trail).set_index('record_id')
    assert decisions.loc['c', ['decision', 'exclusion_reason']].tolist() == ['excluded', 'no data']
    assert reviewer_agreement(trail)['records'].iloc[0] == 4
    assert generate_coding_report(trail) is not None
