"""Search recording for the original mctsv8 search (baseline `mctsv8_a`).

Nothing in mctsv8 changes. `install()` swaps in observers at run time:

    TracingMCTS                     subclass of MCTS; records every rollout (selection path, UCT tables,
                                    new nodes, simulate path, terminal node, back-propagation, token cost)
    ReasoningMCTSNode.find_children registers every new node and gives it a stable id
    ReasoningMCTSNode.gen_fn        records the candidate statistics of every expansion (raw / parsed / dropped,
                                    reward dicts)
    chartqa_mcts.decompose_question_call   hands the raw model outputs to gen_fn's recorder

Without an active TraceSession the patched classes behave exactly like the originals.

Files written per question (prefix = <out>/trees/<question id>), same names as the vpw_v3 tracing:

    <prefix>.trace.jsonl   meta line + one line per rollout, flushed after every rollout (a crash keeps them)
    <prefix>.tree.json     final tree (every node, with original rewards) + final answer selection
    <prefix>.tree.pkl      pickle of ONE plain dict {meta, tree, rollouts, final, error}: no class instances,
                           so it loads without this repository

Node ids follow the expansion order:   r  root,   r/2  third child of the root,   r/2/0  its first child.

Why a plain dict and not the node objects: ReasoningMCTSNode.__getstate__ drops parent / cfg / model, and
MCTS.Q/N/M are keyed by node objects. `set_reward` also overwrites a node's own r0/r1 during back-propagation
(r0 := M[node], r1 := 1.0), so the ORIGINAL rewards exist only if they are copied out at creation time.
"""
import json
import math
import os
import pickle
import tempfile
import threading
import time

from .mcts import MCTS

ROOT_ID = "r"
SCHEMA_VERSION = 1
RAW_KEEP_CHARS = 1500  # raw text kept per dropped candidate (the tail holds the newly generated part)

_LOCAL = threading.local()  # .session: the session of the question this thread works on; .tracer: running rollout


def _num(value):
    """float -> rounded float; None / nan / inf -> None (keeps the JSON valid)."""
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, 6) if math.isfinite(value) else None


def _jsonable(value):
    """Deep copy as plain JSON data: nan/inf -> None, tuples/sets -> lists, unknown objects -> str."""
    return json.loads(json.dumps(_scrub(value), ensure_ascii=False, default=str))


def _scrub(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _scrub(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_scrub(v) for v in value]
    return value


def _atomic_write(path, data, binary=False):
    directory = os.path.dirname(os.fspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".tree.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(descriptor, "wb" if binary else "w", **({} if binary else {"encoding": "utf-8"})) as handle:
            handle.write(data)
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def _usage_delta(after, before):
    if after is None or before is None:
        return None
    out = {}
    for key, value in after.items():
        out[key] = _usage_delta(value, before.get(key, {})) if isinstance(value, dict) else value - before.get(key, 0)
    return out


# ============================================================ session
class TraceSession:
    """Everything recorded for one question. Create it, `with session.active():` run the search, `finalize()`."""

    def __init__(self, prefix, meta, usage_fn=None):
        self.prefix = os.fspath(prefix)
        self.meta = dict(meta, schema_version=SCHEMA_VERSION)
        self.usage_fn = usage_fn
        self.rollouts = []
        self.mcts = None
        os.makedirs(os.path.dirname(self.prefix) or ".", exist_ok=True)
        self._trace = open(self.prefix + ".trace.jsonl", "w", encoding="utf-8")
        self._write_line({"type": "meta", **self.meta})

    # -- thread binding
    def active(self):
        session = self

        class _Binding:
            def __enter__(self_inner):
                self_inner.previous = getattr(_LOCAL, "session", None)
                _LOCAL.session = session
                return session

            def __exit__(self_inner, *exc):
                _LOCAL.session = self_inner.previous
                return False

        return _Binding()

    def usage(self):
        return self.usage_fn() if self.usage_fn else None

    def _write_line(self, record):
        self._trace.write(json.dumps(_jsonable(record), ensure_ascii=False) + "\n")
        self._trace.flush()

    def write_rollout(self, record):
        self.rollouts.append(record)
        self._write_line(record)

    # -- end of the question
    def finalize(self, result=None, error=None):
        """Write tree.json and tree.pkl (also after a failed search) and return a small summary."""
        try:
            tree = export_tree(self.mcts) if self.mcts is not None and self.mcts.root is not None else None
            final = self._final(result)
            payload = _jsonable({
                "meta": self.meta, "tree": tree, "rollouts": self.rollouts, "final": final, "error": error,
            })
            _atomic_write(self.prefix + ".tree.json",
                          json.dumps({"meta": payload["meta"], "tree": payload["tree"], "final": payload["final"],
                                      "error": payload["error"]}, ensure_ascii=False))
            _atomic_write(self.prefix + ".tree.pkl", pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL), binary=True)
            return {"files": [os.path.basename(self.prefix) + s for s in (".trace.jsonl", ".tree.json", ".tree.pkl")],
                    "n_nodes": len(tree["nodes"]) if tree else 0, "n_rollouts": len(self.rollouts),
                    "error": error}
        finally:
            self._trace.close()

    def _final(self, result):
        mcts = self.mcts
        final = {}
        if result:
            vote = (result.get("memory") or {}).get("max_vote_terminal") or {}
            final.update(
                response=result.get("response"), raw_response=result.get("raw_response"),
                answer_extract_status=result.get("answer_extract_status"),
                valid_vote_count=vote.get("valid_vote_count"), excluded_vote_count=vote.get("excluded_vote_count"),
                excluded_candidate_indices=vote.get("excluded_candidate_indices"),
                answer_extractions=vote.get("answer_extractions"),
            )
        if mcts is None or mcts.root is None:
            return final
        ids = mcts.node_ids

        def describe(node, value):
            return {"node": ids.get(node), "value": _num(value),
                    "answer": node.sub_answers[-1] if node.sub_answers else None}

        for name, call in (("vote_terminals", lambda: [describe(n, v) for n, v in mcts.max_vote_terminal(mcts.root)]),
                           ("max_mean_terminal", lambda: describe(*mcts.max_mean_terminal(mcts.root))),
                           ("max_terminal", lambda: describe(*mcts.max_terminal(mcts.root)))):
            try:
                final[name] = call()
            except Exception as error:  # a failed search may have no terminal node
                final[name] = None
                final[name + "_error"] = f"{type(error).__name__}: {error}"
        return final


# ============================================================ MCTS observer
class TracingMCTS(MCTS):
    """MCTS that only observes. With no active TraceSession it is the plain MCTS."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.session = getattr(_LOCAL, "session", None)
        self.rollout_idx = 0
        self.root = None
        self.node_ids = {}
        self.created_at = {}
        self.created_phase = {}
        self.original_rewards = {}
        self.visit_rollouts = {}
        self._rec = None
        self._phase = None
        if self.session is not None:
            self.session.mcts = self

    # -- ids
    def _register(self, node, node_id, phase):
        if node in self.node_ids:
            return False
        self.node_ids[node] = node_id
        self.created_at[node] = self.rollout_idx
        self.created_phase[node] = phase
        # copy NOW: back-propagation later overwrites node._r0 / node._r1 (see module docstring)
        self.original_rewards[node] = (_num(node._r0), _num(node._r1))
        return True

    def on_children(self, node, children):
        """Called by the patched find_children, right after the children of `node` were generated."""
        parent_id = self.node_ids.get(node)
        if parent_id is None or self._rec is None:
            return
        for index, child in enumerate(children):
            if self._register(child, f"{parent_id}/{index}", self._phase or "expand"):
                self._rec["new_nodes"][self._phase or "expand"].append(self.node_ids[child])

    def _ids(self, nodes):
        return [self.node_ids.get(node) for node in nodes]

    # -- rollout
    def rollout(self, node):
        if self.session is None:
            return super().rollout(node)
        self.rollout_idx += 1
        if self.root is None:
            self.root = node
            self._register(node, ROOT_ID, "root")
        self._rec = {
            "type": "rollout", "rollout": self.rollout_idx, "selected_path": [], "expanded": None,
            "simulate_path": [], "final_path": [], "terminal": None,
            "new_nodes": {"expand": [], "simulate": []},
            "decisions": [], "expansions": [], "backprop": [], "error": None,
        }
        started, usage_before = time.time(), self.session.usage()
        _LOCAL.tracer = self
        try:
            super().rollout(node)
        except BaseException as error:
            self._rec["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            _LOCAL.tracer = None
            record, self._rec = self._rec, None
            record["seconds"] = round(time.time() - started, 2)
            record["usage"] = _usage_delta(self.session.usage(), usage_before)
            self.session.write_rollout(record)
        return record

    def _select(self, node):
        path = super()._select(node)
        if self._rec is not None:
            self._rec["selected_path"] = self._ids(path)
        return path

    def _expand(self, node):
        self._phase = "expand"
        try:
            super()._expand(node)
        finally:
            self._phase = None
        if self._rec is not None:
            self._rec["expanded"] = self.node_ids.get(node)

    def _simulate(self, path):
        start = len(path)
        self._phase = "simulate"
        try:
            super()._simulate(path)
        finally:
            self._phase = None
        if self._rec is not None:
            last = path[-1]
            self._rec["simulate_path"] = self._ids(path[start:])
            self._rec["final_path"] = self._ids(path)
            self._rec["terminal"] = {
                "node": self.node_ids.get(last), "is_terminal": bool(last.is_terminal),
                "answer": last.sub_answers[-1] if last.sub_answers else None,
            }

    def _uct_select(self, node):
        chosen = super()._uct_select(node)  # raises exactly like the original would
        if self._rec is not None:
            try:
                parent_visits = self.N.get(node, 0)
                log_n = math.log(1) if (self.prior and parent_visits == 0) else math.log(parent_visits)
                candidates = []
                for child in self.children[node]:
                    visits = self.N.get(child, 0)
                    uct = self._uct(child, log_n)
                    bonus = self.w_exp * math.sqrt(log_n / visits) if visits else self.w_exp * math.sqrt(log_n)
                    candidates.append({"id": self.node_ids.get(child), "visits": visits, "uct": _num(uct),
                                       "exploit": _num(uct - bonus), "bonus": _num(bonus),
                                       "M": _num(self.M.get(child)), "Q": _num(self.Q.get(child, 0.0))})
                self._rec["decisions"].append({
                    "parent": self.node_ids.get(node), "parent_visits": parent_visits, "log_n": _num(log_n),
                    "candidates": candidates, "chosen": self.node_ids.get(chosen)})
            except Exception as error:  # recording must never break the search
                self._rec["decisions"].append({"parent": self.node_ids.get(node), "error": repr(error)})
        return chosen

    def _back_propagate(self, path, reward=0.0):
        before = {item: (self.Q.get(item, 0.0), item.reward) for item in path}
        super()._back_propagate(path, reward)
        if self._rec is not None:
            for item in path:
                q_before, reward_before = before[item]
                node_id = self.node_ids.get(item)
                self.visit_rollouts.setdefault(node_id, []).append(self.rollout_idx)
                self._rec["backprop"].append({
                    "node": node_id, "value": _num(self.Q[item] - q_before), "Q": _num(self.Q[item]),
                    "N": self.N[item], "M": _num(self.M.get(item)),
                    "reward_before": _num(reward_before), "reward_after": _num(item.reward)})


def export_tree(mcts):
    """Plain-data view of the final tree. `r0`/`r1` are the rewards at creation, `search_reward` the final one."""
    nodes, seen, stack = [], set(), [mcts.root]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        node_id = mcts.node_ids.get(node)
        parent_id = node_id.rsplit("/", 1)[0] if node_id and "/" in node_id else None
        r0, r1 = mcts.original_rewards.get(node, (None, None))
        nodes.append({
            "id": node_id, "parent": parent_id, "depth": node.depth,
            "created_at_rollout": mcts.created_at.get(node), "created_phase": mcts.created_phase.get(node),
            "visit_rollouts": mcts.visit_rollouts.get(node_id, []),
            "question": node.sub_questions[-1] if node.sub_questions else None,
            "answer": node.sub_answers[-1] if node.sub_answers else None,
            "r0": r0, "r1": r1,
            "N": mcts.N.get(node, 0), "Q": _num(mcts.Q.get(node)), "M": _num(mcts.M.get(node)),
            "search_reward": _num(node.reward), "is_terminal": bool(node.is_terminal),
            "expanded": node in mcts.children, "children": [mcts.node_ids.get(c) for c in node.children],
        })
        stack.extend(reversed(node.children))
    return {"rollouts": mcts.rollout_idx, "w_exp": mcts.w_exp, "aggr_reward": mcts.aggr_reward,
            "aggr_child": mcts.aggr_child, "nodes": nodes}


# ============================================================ install
_ORIGINALS = {}


def install(chart_module):
    """Patch `chartqa_mcts` (pass the module object). Idempotent; `uninstall()` restores the originals."""
    if _ORIGINALS:
        return
    node_cls = chart_module.ReasoningMCTSNode
    _ORIGINALS.update(module=chart_module, MCTS=chart_module.MCTS, find_children=node_cls.find_children,
                      gen_fn=node_cls.gen_fn, decompose=chart_module.decompose_question_call)
    original_find, original_gen, original_decompose = (
        _ORIGINALS["find_children"], _ORIGINALS["gen_fn"], _ORIGINALS["decompose"])

    def find_children(self):
        children = original_find(self)
        tracer = getattr(_LOCAL, "tracer", None)
        if tracer is not None:
            tracer.on_children(self, children)
        return children

    def decompose_question_call(*args, **kwargs):
        responses = original_decompose(*args, **kwargs)
        _LOCAL.raw_candidates = list(responses)
        return responses

    def gen_fn(self):
        tracer = getattr(_LOCAL, "tracer", None)
        if tracer is None or tracer._rec is None:
            return original_gen(self)
        _LOCAL.raw_candidates = []
        questions, answers, rewards = original_gen(self)
        raw = _LOCAL.raw_candidates
        extract = chart_module.extract_sub_questions_and_answers  # looked up now: includes any runner patch
        dropped = []
        for index, text in enumerate(raw):
            sub_question, sub_answer = extract(text, self.depth)
            if not sub_question or not sub_answer:
                dropped.append({"index": index, "raw": text[-RAW_KEEP_CHARS:]})
        tracer._rec["expansions"].append({
            "parent": tracer.node_ids.get(self), "depth": self.depth, "phase": tracer._phase,
            "n_raw": len(raw), "n_parsed": len(questions), "dropped": dropped,
            "rewards": [_scrub(dict(item)) if isinstance(item, dict) else item for item in rewards],
        })
        return questions, answers, rewards

    chart_module.MCTS = TracingMCTS
    chart_module.decompose_question_call = decompose_question_call
    node_cls.find_children = find_children
    node_cls.gen_fn = gen_fn


def uninstall():
    if not _ORIGINALS:
        return
    module = _ORIGINALS["module"]
    module.MCTS = _ORIGINALS["MCTS"]
    module.decompose_question_call = _ORIGINALS["decompose"]
    module.ReasoningMCTSNode.find_children = _ORIGINALS["find_children"]
    module.ReasoningMCTSNode.gen_fn = _ORIGINALS["gen_fn"]
    _ORIGINALS.clear()
