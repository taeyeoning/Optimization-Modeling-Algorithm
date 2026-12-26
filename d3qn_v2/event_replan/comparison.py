"""Compare a trained policy and the greedy heuristic on the same test cases."""
from collections import Counter
from statistics import fmean

from harbor_common.domain import EPS


def case_plan_metrics(snapshot, input_events, forecasts, success):
    wait_hours = transfer_hours = None
    if success:
        wait_hours = sum(max(0.0, assignment.start - snapshot.ships[sid].eta)
                         for sid, assignment in snapshot.plan.items())
        transfer_hours = sum(snapshot.transfer(sid, assignment.terminal_id)
                             for sid, assignment in snapshot.plan.items())
    return dict(eta_updates=sum(event["type"] == "eta_updated" for event in input_events),
                total_reward=sum(forecast["episode_reward"] for forecast in forecasts),
                wait_hours=wait_hours, transfer_hours=transfer_hours,
                combined_hours=wait_hours + transfer_hours if success else None)


def difference(dqn, greedy):
    return dqn - greedy if dqn is not None and greedy is not None else None


def compare_test_plans(dqn_rows, greedy_rows, training_seed):
    paired = []
    outcomes = Counter(better=0, tied=0, worse=0, both_failed=0, excluded=0)
    metrics = ("total_reward", "wait_hours", "transfer_hours", "combined_hours")
    for dqn, greedy in zip(dqn_rows, greedy_rows, strict=True):
        if any(dqn[key] != greedy[key] for key in ("scenario_id", "expected_status", "eta_updates")):
            raise ValueError("D3QN and Greedy must use the same test scenarios and ETA events")
        dqn_success = dqn["status"] == "success"
        greedy_success = greedy["status"] == "success"
        cost_delta = difference(dqn["combined_hours"], greedy["combined_hours"])
        if dqn["expected_status"] != "success":
            outcome = "excluded"
        elif not dqn_success and not greedy_success:
            outcome = "both_failed"
        elif not greedy_success or (cost_delta is not None and cost_delta < -EPS):
            outcome = "better"
        elif not dqn_success or (cost_delta is not None and cost_delta > EPS):
            outcome = "worse"
        else:
            outcome = "tied"
        outcomes[outcome] += 1
        row = dict(scenario_id=dqn["scenario_id"], kind=dqn["kind"], expected_status=dqn["expected_status"],
                   eta_updates=dqn["eta_updates"], d3qn_status=dqn["status"], greedy_status=greedy["status"],
                   outcome=outcome)
        for metric in metrics:
            row[f"d3qn_{metric}"] = dqn[metric]
            row[f"greedy_{metric}"] = greedy[metric]
            row[f"delta_{metric}"] = difference(dqn[metric], greedy[metric])
        paired.append(row)

    eta_updates = sum(row["eta_updates"] for row in paired)
    eligible = [row for row in paired if row["expected_status"] == "success"]
    common_successes = [row for row in eligible if row["delta_combined_hours"] is not None]

    def policy_summary(policy):
        total_reward = sum(row[f"{policy}_total_reward"] for row in paired)
        successes = sum(row[f"{policy}_status"] == "success" for row in eligible)
        hours = {f"paired_mean_{metric}": fmean(row[f"{policy}_{metric}"] for row in common_successes)
                 if common_successes else None for metric in metrics[1:]}
        return dict(successes=successes, success_rate=successes / len(eligible) if eligible else None,
                    total_reward=total_reward, reward_per_eta_change=total_reward / eta_updates if eta_updates else None,
                    **hours)

    dqn, greedy = policy_summary("d3qn"), policy_summary("greedy")
    delta = {key: difference(dqn[key], greedy[key]) for key in dqn}
    return paired, dict(test_cases=len(paired), feasible_cases=len(eligible), eta_updates=eta_updates,
                        training_seed=training_seed, paired_successes=len(common_successes),
                        d3qn=dqn, greedy=greedy, delta_d3qn_minus_greedy=delta, outcomes=dict(outcomes))


def plot_test_comparison(summary, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    figure = Figure(figsize=(10, 4.1), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(f"D3QN versus Greedy | {summary['test_cases']:,} test scenarios", fontweight="bold")
    labels = ["D3QN", "Greedy"]
    if summary["training_seed"] is not None:
        labels[0] += f"\nSeed {summary['training_seed']}"
    panels = (
        ("Success rate", "success_rate", "{:.1%}", "No feasible scenarios"),
        ("Reward per ETA change", "reward_per_eta_change", "{:.3f}", "No ETA changes"),
        (f"Mean waiting + transfer hours\n{summary['paired_successes']:,} shared successes",
         "paired_mean_combined_hours", "{:.2f}", "No shared successes"),
    )
    for ax, (title, key, fmt, empty) in zip(figure.subplots(1, 3), panels):
        ax.set_title(title, fontsize=10)
        values = [summary[policy][key] for policy in ("d3qn", "greedy")]
        if values[0] is None:
            ax.text(0.5, 0.5, empty, transform=ax.transAxes, ha="center", va="center")
            ax.set_axis_off()
            continue
        bars = ax.bar(labels, values, width=0.55, color=("#235781", "#8793A0"))
        ax.bar_label(bars, labels=[fmt.format(value) for value in values], padding=3)
        if key == "success_rate":
            ax.set_ylim(0, 1.12)
            ax.set_yticks([0, .25, .5, .75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        else:
            ax.margins(y=0.17)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(output, dpi=180)
