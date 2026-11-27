"""Hard citation integrity, NOT a proof that a physical interpretation is true."""
import math
import re


def available_references(document):
    out = []
    def visit(value, pointer):
        if isinstance(value, dict):
            for key, item in value.items():
                visit(item, pointer + "/" + str(key).replace("~", "~0").replace("/", "~1"))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, pointer + "/" + str(index))
        elif value is not None and value != "":
            out.append(pointer)
    visit(document, "")
    return out


def resolve_pointer(document, reference):
    if not reference.startswith("/") or re.search(r"~(?![01])", reference):
        raise ValueError("invalid_reference")
    value = document
    for token in reference[1:].split("/"):
        token = token.replace("~1", "~").replace("~0", "/")
        if isinstance(value, list):
            if not token.isdecimal() or (len(token) > 1 and token.startswith("0")):
                raise ValueError("invalid_index")
            value = value[int(token)]
        else:
            value = value[token]
    if value is None or value == "" or value == [] or value == {}:
        raise ValueError("missing_evidence")
    return value


def same_measurement(actual, cited):
    if isinstance(actual, bool) or isinstance(cited, bool):
        return type(actual) is type(cited) and actual == cited
    if isinstance(actual, (int, float)) and isinstance(cited, (int, float)):
        return math.isfinite(actual) and math.isfinite(cited) and math.isclose(actual, cited, rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(actual, list) and isinstance(cited, list):
        return len(actual) == len(cited) and all(same_measurement(a, b) for a, b in zip(actual, cited))
    if isinstance(actual, dict) and isinstance(cited, dict):
        return actual.keys() == cited.keys() and all(same_measurement(actual[k], cited[k]) for k in actual)
    return type(actual) is type(cited) and actual == cited


def verify_evidence(evidence, observation):
    count = 0
    for item in evidence:
        for citation in item.measurements:
            actual = resolve_pointer(observation, citation.observation_ref)
            if "observed_value" in citation.model_fields_set and not same_measurement(actual, citation.observed_value):
                raise ValueError("cited_value_mismatch")
            citation.observed_value = actual
            count += 1
    return {"passed": True, "citations_checked": count, "scope": "reference_and_value_integrity_not_physical_confirmation"}
