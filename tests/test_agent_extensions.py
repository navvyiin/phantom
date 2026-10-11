from pathlib import Path
import json
import pytest
from phantom.agent.grounding import NumericClaim, validate_numeric_claims, validate_answer_text_numbers
from phantom.agent.rag import LexicalKnowledgeBase
from phantom.agent.evaluation import EvaluationCase, assert_eval_suite, bootstrap_mean_ci, paired_bootstrap_difference
from phantom.agent.briefs import build_scene_brief, MANDATORY_LIMITATIONS
from phantom.agent.openai_tools import build_tool_specs


def test_numeric_claim_provenance_rejects_unsupported_values():
    outputs=[{"tool_name":"detections_by_region","result_id":"q-1","data":{"count":3,"length_m":42.5}}]
    good=NumericClaim(3,"detections","detections_by_region","q-1","count")
    assert validate_numeric_claims([good],outputs)["valid"]
    bad=NumericClaim(4,"detections","detections_by_region","q-1","count")
    assert not validate_numeric_claims([bad],outputs)["valid"]
    textcheck=validate_answer_text_numbers("The query returned 3 detections.",[3])
    assert textcheck['valid']


def test_rag_returns_source_path(tmp_path):
    (tmp_path/'methods.md').write_text('CFAR false alarm probability is controlled using a statistically calibrated threshold.')
    kb=LexicalKnowledgeBase.from_directory(tmp_path)
    found=kb.search('CFAR threshold false alarm',top_k=2)
    assert found and found[0]['source']=='methods.md' and found[0]['score']>0


def test_eval_suite_and_bootstrap_intervals():
    cases=[EvaluationCase(str(i),f'Question {i}','0',('detections_by_region',),True,(f'query:{i}',)) for i in range(59)]
    cases.append(EvaluationCase('unanswerable','What was the captain intending?','abstain',(),False,()))
    assert_eval_suite(cases)
    ci=bootstrap_mean_ci(__import__('numpy').array([1,1,0,1,0]),n_bootstrap=500)
    assert ci['lower']<=ci['mean']<=ci['upper']
    diff=paired_bootstrap_difference(__import__('numpy').array([1,1,1]),__import__('numpy').array([0,1,0]),n_bootstrap=500)
    assert diff['n_pairs']==3


def test_brief_has_ranked_candidates_and_mandatory_limitations():
    text=build_scene_brief(scene={'scene_id':'scene-1','acquired_at':'2026-01-01T00:00:00Z'},summary={'detection_count':2},candidates=[{'detection_id':'d1','dark_posterior':.8},{'detection_id':'d2','dark_posterior':.2}],processing={'model_version':'v1'})
    assert '## Limitations' in text and MANDATORY_LIMITATIONS in text
    assert text.index('d1')<text.index('d2')


def test_openai_tool_specs_are_strict_and_contain_required_modules():
    specs=build_tool_specs()
    names={item['name'] for item in specs}
    assert {'detections_by_region','fetch_ais_track','compare_passes','dark_posterior','compute_density'} <= names
    assert all(item['strict'] is True for item in specs)


def test_answer_prose_audit_rejects_figures_absent_from_tool_results():
    from phantom.agent.grounding import validate_answer_against_tool_outputs
    outputs = [{"tool_name": "detections_by_region", "result_id": "q1", "data": {"count": 3, "length_m": 42.5}}]
    assert validate_answer_against_tool_outputs("The tool returned 3 detections, with a length of 42.5 metres.", outputs)["valid"]
    rejected = validate_answer_against_tool_outputs("The tool returned 3 detections and 19 were unmatched.", outputs)
    assert not rejected["valid"]
    assert 19 in rejected["unsupported_numeric_tokens"]


def test_rag_wrapper_retrieves_and_passes_context_to_agent(tmp_path):
    import json
    from types import SimpleNamespace
    from phantom.agent.rag import run_tool_agent_with_rag

    note = tmp_path / "radar.md"
    note.write_text("Matched filtering improves detection of a known point-spread function.", encoding="utf-8")
    kb = LexicalKnowledgeBase.from_directory(tmp_path)

    class FakeResponses:
        def __init__(self):
            self.instructions = ""

        def create(self, **kwargs):
            self.instructions = kwargs["instructions"]
            output = {"answer": "The method note describes matched filtering.", "abstained": False, "numeric_claims": [], "sources_used": []}
            return SimpleNamespace(output_text=json.dumps(output), output=[], usage=None)

    class FakeClient:
        def __init__(self):
            self.responses = FakeResponses()

    client = FakeClient()
    result = run_tool_agent_with_rag(
        question="Explain matched filtering", knowledge_base=kb, client=client,
        model="test-model", tool_specs=[], handlers={},
    )
    assert result["rag_chunks_retrieved"] == 1
    assert result["rag_sources"][0]["source"] == "radar.md"
    assert "Matched filtering improves detection" in client.responses.instructions
    assert result["abstained"] is False
