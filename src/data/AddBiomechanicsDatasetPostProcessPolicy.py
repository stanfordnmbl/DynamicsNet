# Logic for handling dataset-specific post_process handling
# Adapted from ChatGPT implementation
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, List, Set, Optional
import hashlib
import numpy as np

TrialKey = Tuple[str, str, int]  # (input_path, original_name, split_ix)


def write_to_log(log, message):
    log.write(message)
    log.flush()

@dataclass(frozen=True)
class PolicyDecision:
    drop: bool = False
    drop_reason: str = ""
    requires_manual_review: bool = False
    exempt_from_only_reviewed: bool = False
    selected_random_review: bool = False


def stable_seed(text: str, base_seed: int = 42) -> int:
    h = hashlib.md5(f"{base_seed}|{text}".encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def dataset_name_from_path(input_path: str) -> str:
    """
    Expected path: .../<Dataset_Formatted_No_Arm>/subject_x/subject_x.b3d
    """
    p = Path(input_path)
    if len(p.parents) >= 2:
        ds = p.parents[1].name.lower()
        return ds.replace("_formatted_no_arm", "")
    return p.stem.lower()


def make_trial_key(trial_proto, input_path: str) -> TrialKey:
    return (str(input_path), str(trial_proto.getOriginalTrialName()), int(trial_proto.getSplitIndex()))


def trial_tokens(trial_name: str) -> Dict[str, bool]:
    t = trial_name.strip().lower()
    return {
        # Camargo
        "camargo_levelground": "levelground_" in t,
        "camargo_ramp": "ramp_" in t,
        "camargo_stair": "stair_" in t,

        # Carter
        "carter_static": "static_" in t,

        # Falisse
        "falisse_gait": "gait_" in t,
        "falisse_stairdown": "stairdown_" in t,
        "falisse_stairup": "stairup_" in t,
        "falisse_sts": "sts_" in t,
        "falisse_squat": "squat_" in t,
        "falisse_squatjump": "squatjump_" in t,

        # Han
        "han_walk": "_walk_" in t,
        "han_step": "_step_" in t,
    }


def has_any_force_above_threshold(trial_proto, thresh_n: float = 15.0) -> bool:
    plates = trial_proto.getForcePlates()
    for plate in plates:
        f = np.asarray(plate.forces)
        if f.size == 0:
            continue
        if np.any(np.linalg.norm(f, axis=1) > thresh_n):
            return True
    return False


def sorted_pool(pool: List[Tuple[str, int, TrialKey]]) -> List[Tuple[str, int, TrialKey]]:
    """
    Deterministic ordering before rng.choice.
    """
    return sorted(pool, key=lambda x: (x[0], x[1], x[2][0], x[2][1], x[2][2]))


def sample_global_trial_keys_for_review(
    *,
    pool: List[Tuple[str, int, TrialKey]],  # (input_path, trial_ix, trial_key)
    seed_tag: str,
    quota: int,
    global_seed: int,
):
    """
    Global deterministic sampling over an already-collected cross-file pool.
    Returns (selected_keys, selected_rows)
    """
    pool = sorted_pool(pool)
    k = min(quota, len(pool))
    if k == 0:
        return set(), []

    rng = np.random.default_rng(stable_seed(f"GLOBAL|{seed_tag}", global_seed))
    idx = rng.choice(len(pool), size=k, replace=False)
    selected_rows = [pool[i] for i in idx]
    selected_keys = {row[2] for row in selected_rows}
    return selected_keys, selected_rows


def decide_dataset_policy(
    dataset_name: str,
    trial_name: str,
    trial_key: TrialKey,
    camargo_selected_for_file: Optional[Dict[str, Set[tuple]]],
    han_selected_for_file: Optional[Set[tuple]],
) -> PolicyDecision:
    tok = trial_tokens(trial_name)
    ds = dataset_name.lower()

    # CAMARGO:
    # Keep only selected random-review for levelground/ramp/stair.
    # Use treadmill as is.
    if ds == "camargo2021":
        camargo_groups = ["camargo_levelground", "camargo_ramp", "camargo_stair"]

        for tok_key in camargo_groups:
            group_key = tok_key.split("_")[1]
            if tok[tok_key]:
                selected = trial_key in camargo_selected_for_file.get(group_key, set())
                return PolicyDecision(
                    drop=not selected,
                    drop_reason="" if selected else f"Camargo {group_key}_ not in selected random-review set",
                    requires_manual_review=selected,
                    selected_random_review=selected,
                )

        return PolicyDecision(exempt_from_only_reviewed=True)  # for treadmill data

    # CARTER:
    # Default all static trials to not missing GRF after other post_process checks.
    # Use treadmill trials as is.
    elif ds == "carter2023":
        return PolicyDecision(exempt_from_only_reviewed=True)  # for treadmill data

    # FALISSE:
    # review Gait_/StairDown_/StairUp_
    # STS_/Squat_/Squatjump_ OK
    elif ds == "falisse2017":
        if tok["falisse_gait"] or tok["falisse_stairdown"] or tok["falisse_stairup"]:
            return PolicyDecision(requires_manual_review=True)
        if tok["falisse_sts"] or tok["falisse_squat"] or tok["falisse_squatjump"]:
            return PolicyDecision(exempt_from_only_reviewed=True)
        return PolicyDecision(requires_manual_review=True)  # safe default

    # HAN:
    # drop step trials
    # review all _walk_
    # random HAN_OTHER_QUOTA others require review
    elif ds == "han2023":
        if tok["han_step"]:
            return PolicyDecision(drop=True, drop_reason="Han step trial excluded")
        if tok["han_walk"]:
            return PolicyDecision(requires_manual_review=True)
        selected = trial_key in han_selected_for_file
        if selected:
            return PolicyDecision(requires_manual_review=True, selected_random_review=True)
        return PolicyDecision(drop=True, drop_reason="Han other not in selected random-review set")  # for all other trials

    # TIZIANA: still require manual review for surviving trials; but use existing manual reviews
    elif ds == "tiziana2019":
        return PolicyDecision(requires_manual_review=True, exempt_from_only_reviewed=False)

    # WANG: mark all OK (after standard checks)
    elif ds == "wang2023":
        return PolicyDecision(exempt_from_only_reviewed=True)
    
    # Other (mostly treadmill) datasets: make exempt from only_reviewed
    elif ds in ["santos2017", "hamner2013", "tan2021", "tan2022", "moore2015", "li2021", "vanderzee2022"]:
        return PolicyDecision(exempt_from_only_reviewed=True)
    
    else:
        return PolicyDecision()  # legacy behavior
    

def apply_dataset_policy_to_trials(
    *,
    dataset_name: str,
    input_path: str,
    only_reviewed: bool,
    passed_standard: Set[int],
    drop_trials: Set[int],
    reviewed_by_trial: Dict[int, bool],
    trial_name_by_trial: Dict[int, str],
    trial_key_by_trial: Dict[int, Tuple[str, str, int]],
    selected_random_review: Dict[int, bool],
    requires_manual_review: Dict[int, bool],
    policy_drop_reason: Dict[int, str],
    camargo_selected_for_file,
    han_selected_for_file,
    dropped_trials_log
) -> None:
    for t in sorted(passed_standard):
        if t in drop_trials:
            continue

        tname = trial_name_by_trial[t]
        key = trial_key_by_trial[t]
        reviewed = reviewed_by_trial.get(t, False)

        decision = decide_dataset_policy(
            dataset_name=dataset_name,
            trial_name=tname,
            trial_key=key,
            camargo_selected_for_file=camargo_selected_for_file,
            han_selected_for_file=han_selected_for_file,
        )

        selected_random_review[t] = decision.selected_random_review
        requires_manual_review[t] = decision.requires_manual_review

        if decision.drop:
            drop_trials.add(t)
            policy_drop_reason[t] = decision.drop_reason
            write_to_log(dropped_trials_log, f"{input_path} trial {tname}: policy drop ({decision.drop_reason})\n")
            continue

        if decision.requires_manual_review and (not reviewed):
            if only_reviewed:
                drop_trials.add(t)
                policy_drop_reason[t] = "requires manual review but not reviewed"
                write_to_log(dropped_trials_log, f"{input_path} trial {tname}: dropped (requires review, not reviewed)\n")
                continue

        if only_reviewed and (not decision.requires_manual_review) and (not decision.exempt_from_only_reviewed):
            if not reviewed:
                drop_trials.add(t)
                policy_drop_reason[t] = "default only_reviewed behavior (not reviewed)"
                write_to_log(dropped_trials_log, f"{input_path} trial {tname}: dropped default only_reviewed behavior\n")
                continue

# Helpers for b3d writing and trial selection polocy
def log_trial_decisions(
    *,
    decisions_writer,
    subject,
    input_path: str,
    dataset_name: str,
    only_reviewed: bool,
    drop_trials: Set[int],
    reviewed_by_trial: Dict[int, bool],
    selected_random_review: Dict[int, bool],
    requires_manual_review: Dict[int, bool],
    policy_drop_reason: Dict[int, str],
    trial_name_by_trial: Dict[int, str],
    original_name_by_trial: Dict[int, str],
    split_ix_by_trial: Dict[int, int],
):
    for t in range(subject.getNumTrials()):
        tname = trial_name_by_trial.get(t, subject.getTrialName(t))
        oname = original_name_by_trial.get(t, "")
        six = split_ix_by_trial.get(t, -1)
        reviewed = reviewed_by_trial.get(t, False)
        sel = selected_random_review.get(t, False)
        req = requires_manual_review.get(t, False)
        pdrop = policy_drop_reason.get(t, "")
        final_keep = (t not in drop_trials)
        decisions_writer.writerow([
            input_path, dataset_name, t, tname, oname, six,
            reviewed, sel, req, only_reviewed, pdrop, final_keep
        ])
    