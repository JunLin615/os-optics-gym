"""Optional text adapter for the single-call subset of a pinned Qwen chat template."""

import json

from ..imaging.design import lens_model, named, optical_order
from ..records import canonical, require, unique_fields
from . import request

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
TEMPLATE_SHA256 = "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"
END = "<|im_end|>"


def _prescription(project):
    lenses = []
    for key in optical_order(project)[1:]:
        model = lens_model(project, key)
        part = named(project["components"], "instance_id", key)
        front, back = model["surfaces"]
        lenses.append({"id": key, "z_mm": part["nominal_pose"]["position_mm"][2],
                       "front_mm": front.get("radius_mm"), "back_mm": back.get("radius_mm"),
                       "thickness_mm": back["vertex_z_mm"], "glass": model["media"][0]})
    return lenses


def _state(state):
    return {k: state[k] for k in ("branch", "kit_node", "remaining", "terminal")}


def _reading(reading):
    spots = reading["evidence"]["spots"]
    return {"meets": reading["meets"], "available": reading["available"],
            "rms_um": {s["source"]: s["rms_um"] for s in spots},
            "rays": {s["source"]: s["rays_arrived"] for s in spots}}


def _result(name, result):
    if not result:
        return result
    if name in ("measure", "submit"):
        return _reading(result)
    if name == "compare":
        return {k: _reading(v) for k, v in result.items()}
    if name == "inspect":
        return {"lenses": _prescription(result["project"]),
                "reading": _reading(result["reading"]) if result["reading"] else None}
    if name in ("optimize", "tolerance"):
        study = result["study"]
        summary = {k: study[k] for k in ("work", "nominal_mm", "met") if k in study}
        if "best" in study.get("proxy", {}):
            summary["proxy_mm"] = study["proxy"]["best"]["candidate"]["R"]
        if "reading" in result:
            summary["reading"] = _reading(result["reading"])
        return summary
    return result


def assistant(call):
    """Map just the action to a function call. The harness owns the cursor and ID."""
    fn = {"name": call["name"], "arguments": json.loads(canonical(call["arguments"]))}
    return {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": fn}]}


def messages(view):
    """Project only the supplied prefix. Function descriptions live in our system message."""
    initial, *history = view["messages"]
    content = initial["content"]
    brief = content["brief"]
    catalog = {t["name"]: sorted(t["parameters"]["properties"]) for t in view["tools"]}
    instructions = (content["task"] + " Return a single <tool_call> JSON object with name and arguments, "
                    "then </tool_call>. Edit the allowed selectors with unit and value. "
                    "Use zero curvature for a plane. Signed radius magnitude is 15 to 500 mm. "
                    "The stop is at z=0. Functions and argument names " + canonical(catalog))
    if "insert" in brief["allowed_ops"]:
        instructions += (" For insert use front_mm, back_mm, gap_mm, thickness_mm and glass "
                         "(N-BK7 or FUSED-SILICA) instead of unit and value.")
    task = {k: v for k, v in brief.items() if k not in ("initial", "schema", "allowed_ops")}
    task.update(lenses=_prescription(brief["initial"]), state=_state(content["state"]))
    result = [{"role": "system", "content": instructions}, {"role": "user", "content": canonical(task)}]
    for call, reply in zip(history[::2], history[1::2], strict=True):
        require(call["call_id"] == reply["call_id"] and call["name"] == reply["name"], "Wrong tool reply")
        response = reply["content"]
        body = {"id": reply["call_id"], "name": reply["name"], "error": response["error"],
                "cost": response["cost"], "state": _state(response["observation"]),
                "result": _result(reply["name"], response["result"])}
        result.extend((assistant(call), {"role": "tool", "content": canonical(body)}))
    return result


def completion(message):
    """Include the end-of-turn token in the supervised action."""
    call, = message["tool_calls"]
    fn = call["function"]
    payload = json.dumps({"name": fn["name"], "arguments": fn["arguments"]}, ensure_ascii=False, allow_nan=False)
    return f"<tool_call>\n{payload}\n</tool_call>{END}"


def render(chat):
    """Render system, user and complete assistant/tool pairs, ready for generation."""
    require(len(chat) >= 2 and len(chat) % 2 == 0, "Incomplete exchange")
    parts = []
    for msg, role in zip(chat[:2], ("system", "user"), strict=True):
        require(msg["role"] == role, "Unexpected message")
        parts.append(f'<|im_start|>{role}\n{msg["content"]}{END}\n')
    start = "<|im_start|>assistant\n"
    for action, reply in zip(chat[2::2], chat[3::2], strict=True):
        require(action["role"] == "assistant" and reply["role"] == "tool", "Expected a tool exchange")
        parts.extend((start, completion(action), "\n<|im_start|>user\n<tool_response>\n",
                      reply["content"], f"\n</tool_response>{END}\n"))
    return "".join(parts) + start


def parse(text, view):
    """Accept one JSON function call, with or without a tokenizer-stripped turn terminator."""
    require(type(text) is str and view["next_id"] is not None, "Expected a live turn")
    body = text.strip().removesuffix(END).rstrip()
    require(body.startswith("<tool_call>") and body.endswith("</tool_call>"), "Expected one tool call")
    payload = body.removeprefix("<tool_call>").removesuffix("</tool_call>")
    try:
        fn = json.loads(payload, object_pairs_hook=unique_fields)
        canonical(fn)  # Reject nonfinite arguments before dispatch.
    except (ValueError, RecursionError) as error:
        raise ValueError("Invalid call JSON") from error
    require(type(fn) is dict and fn.keys() == {"name", "arguments"}
            and fn["name"] in [t["name"] for t in view["tools"]]
            and type(fn["arguments"]) is dict, "Unknown function or invalid arguments")
    return request(view, fn["name"]) | {"arguments": fn["arguments"]}
