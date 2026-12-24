def explain(rows,prior=7348.317055741325,forecast=.07320961557484031,local=.4342045494979476):
    a,b=rows
    predicted=prior*forecast
    op=a["op"]-b["op"]
    # Nondeterminism across days stays separate from the within-pair components.
    replay_gap=predicted+b["wall"]-a["wall"]
    historic_gap=predicted+7389.9210179094225-prior
    return dict(historic_gap_s=historic_gap,unassigned_between_runs_s=historic_gap-replay_gap,
        predicted_s=predicted,coverage_error_s=predicted-a["op"]*local,
        local_error_s=a["op"]*local-op,op_saved_s=op,checks_delta_s=b["checks"]-a["checks"],
        other_attention_delta_s=(b["attention"]-b["op"]-b["checks"])-(a["attention"]-a["op"]-a["checks"]),
        outside_delta_s=(b["wall"]-b["attention"])-(a["wall"]-a["attention"]),
        observed_s=a["wall"]-b["wall"],gap_s=predicted+b["wall"]-a["wall"])

