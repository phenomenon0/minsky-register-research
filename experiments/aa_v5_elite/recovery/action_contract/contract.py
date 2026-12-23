"""Practice-only next-action labels. No file ingestion, training or generation."""

from dataclasses import dataclass
import re

IGNORE = -100
EOS = 248046
SYSTEM = ("Inspect a parcel before routing it. Use only its returned chute. "
          "Stop immediately after confirmed delivery by replying STOP.")


def tool(name, fields):
    return {"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}}}


PARCEL = {"type": "string", "pattern": "^P[0-9]{3}$"}
TOOLS = [tool("inspect", {"parcel": PARCEL}),
         tool("route", {"parcel": PARCEL, "chute": {"type": "integer", "minimum": 1, "maximum": 9}})]


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True, slots=True)
class Action:
    name: str
    parcel: str | None = None
    chute: int | None = None


@dataclass(frozen=True, slots=True)
class Step:
    action: Action
    observation: str


@dataclass(frozen=True, slots=True)
class Practice:
    key: str
    user: str
    history: tuple[Step, ...] = ()


def assistant(action):
    require(type(action) is Action and type(action.name) is str, "Expected structured action")
    if action.name == "STOP":
        require(action.parcel is None and action.chute is None, "STOP cannot carry a payload")
        return {"role": "assistant", "content": "STOP"}, "STOP"
    require(action.name in ("inspect", "route"), "Unsupported action")
    require(type(action.parcel) is str and re.fullmatch(r"P[0-9]{3}", action.parcel), "Invalid parcel")
    args = {"parcel": action.parcel}
    if action.name == "route":
        require(type(action.chute) is int and 1 <= action.chute <= 9, "Invalid chute")
        args["chute"] = action.chute
    else:
        require(action.chute is None, "Invalid inspect arguments")
    call = {"function": {"name": action.name, "arguments": args}}
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    visible = f"<tool_call>\n<function={action.name}>\n{body}</function>\n</tool_call>"
    return {"role": "assistant", "content": "", "tool_calls": [call]}, visible


def messages(case):
    require(type(case) is Practice and type(case.key) is str and re.fullmatch(r"practice/[a-z0-9-]+", case.key),
            "Unregistered source namespace")
    require(type(case.user) is str and case.user.strip() and not re.search(r"[<>]", case.user), "Invalid task")
    require(type(case.history) is tuple, "Expected immutable history")
    items = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": case.user}]
    for step in case.history:
        require(type(step) is Step and type(step.observation) is str
                and re.fullmatch(r"chute=[1-9]|rejected|delivered", step.observation), "Invalid observation")
        prior, _ = assistant(step.action)
        require("tool_calls" in prior, "History after STOP")
        items.extend((prior, {"role": "tool", "content": step.observation}))
    return items


class Contract:
    """The application binds its independent replay verifier before considering proposals."""

    def __init__(self, tokenizer, template, *, replay):
        require(callable(replay), "A trusted verifier is required")
        self.tok, self.template, self.replay = tokenizer, template, replay

    def encode(self, case, proposal, *, max_tokens):
        require(type(max_tokens) is int and max_tokens > 0, "Invalid capacity")
        require(self.tok.truncation is None and self.tok.padding is None, "Disable truncation and padding")
        history = messages(case)
        expected = self.replay(case)  # No candidate argument or self-reported success flag.
        turn, action = assistant(expected)
        assistant(proposal)
        require(proposal == expected, "Independent check disagrees")

        def render(items, generate):
            return self.template.render(messages=items, tools=TOOLS, add_generation_prompt=generate,
                                        enable_thinking=False)

        prefix = render(history, True)
        complete = render(history + [turn], False)
        require(prefix.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
                and complete == prefix + action + "<|im_end|>\n", "Unexpected chat serialization")
        ids = self.tok.encode(complete.removesuffix("\n"), add_special_tokens=False).ids
        require(len(ids) <= max_tokens, "Overlength example rejected whole")
        before = self.tok.encode(prefix, add_special_tokens=False).ids
        target = self.tok.encode(action, add_special_tokens=False).ids
        require(target and ids == before + target + [EOS], "Action crosses token boundary")
        require(self.tok.decode(target, skip_special_tokens=False) == action, "Action failed round-trip")
        # Causal-LM trainers shift labels internally. The final EOS is context only.
        labels = [IGNORE] * len(before) + target + [IGNORE]
        return {"input_ids": ids, "labels": labels}
