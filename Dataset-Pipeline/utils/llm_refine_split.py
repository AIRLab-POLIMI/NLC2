"""Split predicate clusters into sub-clusters of equivalent predicates with a local LLM.

Members are visited from most to least frequent. A member joins the first
sub-cluster whose head (most frequent member) the LLM finds equivalent, if a
strict majority of that sub-cluster's members agree; otherwise it starts a new
sub-cluster. Each sub-cluster is labeled by its head. A reply without yes or no
counts as yes and is logged to llm_unparsed.json.
"""
import os
import re
import json

_LLM = None  # cached (model, tokenizer, model_name), so the LLM loads once per process
_SYSTEM_PROMPT = (
    "You are a linguistic annotator for a scene-graph dataset. You are given two "
    "relationship predicates. Decide whether they describe the SAME visual relationship.\n"
    "Answer yes when they differ only in articles/determiners (a, the), verb inflection (wear / wears / wearing), spelling or typos (toward / towards), word order (green helmet / helmet green), synonyms (cat / kitty, photo / picture), equivalent particles(at / by), typing errors, equivalent prepositions, equivalent predicates. Consider equivalent if they differ mainly on a subject or object at the start or end of the predicate, focus just on the predicate meaning equivalence.\n"
    "Answer no when their meaning significantly differs, for example, a opposite side or direction (left vs "
    "right).\n"
    "Reply strictly with a single word: yes or no."
)

# Few-shot examples (predicate_a, predicate_b, answer) taken from VG150 clusters.
_FEWSHOT = [
    ("covered_in", "covered_with", "yes"),
    ("wearing", "holding", "no"),
    ("on", "on_top_of", "yes"),
    ("on_bottom_of", "o_bottom_of", "yes"),
    ("parked_in", "parked_inside", "yes"),
]


def _load_llm(model_name):
    """Load the LLM and tokenizer once per process; return (model, tokenizer)."""
    global _LLM
    if _LLM is not None and _LLM[2] == model_name:
        return _LLM[0], _LLM[1]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=(torch.float16 if device == "cuda" else torch.float32),
        device_map=device,
    )
    model.eval()
    print(f"LLM loaded for cluster refinement: {model_name} on {device}")
    _LLM = (model, tokenizer, model_name)
    return model, tokenizer


def _build_pair_prompt(a, b, predexample, max_examples):
    """Render a predicate pair (with example triplets) as a yes/no question."""
    lines = ["Do these two predicates describe the same visual relationship?", ""]
    for pred in (a, b):
        surface = pred.replace("_", " ")
        shown = (predexample.get(pred) or [])[:max_examples]
        ex_str = "; ".join(
            f"{s.replace('_', ' ')} {surface} {o.replace('_', ' ')}"
            for s, o in shown
        )
        lines.append(f'  - "{pred}"  (e.g. {ex_str})' if ex_str else f'  - "{pred}"')
    lines += ["", "Answer with a single word: yes or no."]
    return "\n".join(lines)


def _build_messages(a, b, predexample, max_examples):
    """Assemble the system prompt, few-shot yes/no turns, and the real pair."""
    messages = [{"role": "system", "content": _SYSTEM_PROMPT}]
    for shot_a, shot_b, shot_ans in _FEWSHOT:
        messages.append(
            {"role": "user",
             "content": _build_pair_prompt(shot_a, shot_b, {}, max_examples)}
        )
        messages.append({"role": "assistant", "content": shot_ans})
    messages.append(
        {"role": "user",
         "content": _build_pair_prompt(a, b, predexample, max_examples)}
    )
    return messages


def _parse_yes_no(response):
    """Return (same, parsed); a reply without yes or no gives (True, False), keeping the member."""
    m = re.search(r"\b(yes|no)\b", response, re.IGNORECASE)
    if m is None:
        return True, False
    return m.group(1).lower() == "yes", True


def classify_pair(label, member, predexample, model, tokenizer,
                  max_examples=5, max_new_tokens=8):
    """Ask the LLM whether `label` and `member` describe the same visual relationship.

    Returns (same, parsed, response): same is False when the member should be
    separated, parsed is False when the reply has no yes or no, and response is
    the raw reply.
    """
    import torch

    messages = _build_messages(label, member, predexample, max_examples)
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=(tokenizer.pad_token_id or tokenizer.eos_token_id),
        )
    gen = out[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(gen, skip_special_tokens=True)
    same, parsed = _parse_yes_no(response)
    return same, parsed, response


def _freq_key(freq_dict):
    """Sort key: most frequent first, predicate string as deterministic tiebreak."""
    return lambda p: (-freq_dict.get(p, 0), p)


def _ask(a, b, predexample, model, tokenizer, max_examples, votes, unparsed):
    """Cached yes/no query. `a` is the more frequent predicate of the pair."""
    key = (a, b) if a <= b else (b, a)
    if key in votes:
        return votes[key]

    same, parsed, response = classify_pair(
        a, b, predexample, model, tokenizer, max_examples
    )
    if not parsed:
        unparsed.append({"label": a, "member": b, "response": response})
    votes[key] = same
    return same


def _split_cluster(members, freq_dict, predexample, model, tokenizer,
                   max_examples, votes, unparsed):
    """Partition one cluster into sub-groups of equivalent predicates.

    Returns a list of sub-groups, each ordered most-frequent-first, so a
    sub-group's head is its label.
    """
    subgroups = []

    for m in sorted(members, key=_freq_key(freq_dict)):
        for g in subgroups:
            # Ask the head first: a "no" rejects the group with one query.
            if not _ask(g[0], m, predexample, model, tokenizer,
                        max_examples, votes, unparsed):
                continue
            # Then the other members vote; the head's yes counts.
            yes = 1 + sum(
                _ask(x, m, predexample, model, tokenizer,
                     max_examples, votes, unparsed)
                for x in g[1:]
            )
            if yes * 2 > len(g):
                g.append(m)
                break
        else:
            subgroups.append([m])

    return subgroups


def split_cluster_map(rep_groups, freq_dict, predexample, model, tokenizer,
                      audit_path=None, max_examples=3):
    """Split every multi-member cluster into sub-clusters of equivalent predicates.

    freq_dict ({predicate: count}) sets the visit order, so each sub-cluster is
    labeled by its most frequent member. Returns (cluster_map, rep_groups,
    decisions), where decisions lists the sub-clusters of each cluster that was
    split. If audit_path is set, decisions are written there and unparseable
    replies to llm_unparsed.json in the same folder.
    """
    new_cluster_map = {}
    new_rep_groups = {}
    decisions = {}
    unparsed = []

    n_multi = sum(1 for m in rep_groups.values() if len(m) > 1)
    print(f"LLM split: {n_multi:,} multi-member clusters to partition")

    n_queries = 0
    n_subgroups = 0
    processed = 0
    for rep, members in rep_groups.items():
        if len(members) < 2:
            subgroups = [list(members)]
        else:
            votes = {}
            subgroups = _split_cluster(
                members, freq_dict, predexample, model, tokenizer,
                max_examples, votes, unparsed,
            )
            n_queries += len(votes)
            processed += 1
            if processed % 25 == 0:
                print(f"  … {processed:,} clusters partitioned "
                      f"({n_queries:,} pairs queried)")

        n_subgroups += len(subgroups)
        if len(subgroups) > 1:
            decisions[rep] = [{"label": g[0], "members": g} for g in subgroups]

        for g in subgroups:
            label = g[0]
            for m in g:
                new_cluster_map[m] = label
            new_rep_groups[label] = g

    if audit_path:
        os.makedirs(os.path.dirname(audit_path), exist_ok=True)
        with open(audit_path, "w") as f:
            json.dump(decisions, f, indent=2)
        print(f"✓ Saved LLM split decisions ({len(decisions):,}) → {audit_path}")

        unparsed_path = os.path.join(os.path.dirname(audit_path), "llm_unparsed.json")
        with open(unparsed_path, "w") as f:
            json.dump(unparsed, f, indent=2)
        if unparsed:
            print(f"⚠ {len(unparsed):,} unparseable answers (treated as yes) "
                  f"logged → {unparsed_path}")

    print(
        f"✓ LLM split: {len(decisions):,} clusters split, "
        f"{n_subgroups:,} sub-clusters, {n_queries:,} pairs queried, "
        f"{len(unparsed):,} unparseable; "
        f"representatives {len(rep_groups):,} → {len(new_rep_groups):,}"
    )
    return new_cluster_map, new_rep_groups, decisions
