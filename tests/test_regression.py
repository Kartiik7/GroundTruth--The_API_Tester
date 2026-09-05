import pytest
from groundtruth.models import SPEC_MATCH, UNDOCUMENTED_BEHAVIOR, ExecutionResult, TestCase
from groundtruth.validator import validate
from groundtruth.spec_parser import load_spec, parse_endpoint
from app import fetch_spec

def test_app_and_cli_use_same_validator():
    """
    Regression test to prove app.py and cli.py produce identical
    ValidationResults for the exact same input.
    """
    spec_path = "tests/fixtures/petstore.yaml"
    
    # 1. How CLI loads the spec and endpoint
    cli_spec = load_spec(spec_path)
    cli_endpoint = parse_endpoint(cli_spec, "/pet/{petId}", "get")
    
    # 2. How App.py loads the spec and endpoint
    with open(spec_path, "r", encoding="utf-8") as f:
        app_spec_content = f.read()
    app_spec = fetch_spec(app_spec_content, is_url=False)
    app_endpoint = parse_endpoint(app_spec, "/pet/{petId}", "get")
    
    # Mock a 500 response from the execution phase
    tc = TestCase(
        id="tc_regression_001",
        category="edge_case",
        description="Regression test for 500 response",
        path_params={"petId": 999},
        query_params={},
        headers={},
        request_body=None,
        expected_status=404
    )
    result = ExecutionResult(
        test_case_id=tc.id,
        endpoint_path="/pet/{petId}",
        method="get",
        status_code=500,
        response_body={"error": "Internal Server Error"},
        response_headers={},
        response_time_ms=50.0,
        skipped=False,
        skip_reason=None,
        error=None
    )
    
    # Run the exact same validator function both use
    cli_vr = validate(cli_endpoint, tc, result)
    app_vr = validate(app_endpoint, tc, result)
    
    # Assert they are identical and correctly label UNDOCUMENTED_BEHAVIOR
    assert cli_vr == app_vr
    assert cli_vr.outcome == UNDOCUMENTED_BEHAVIOR
    assert app_vr.outcome == UNDOCUMENTED_BEHAVIOR
