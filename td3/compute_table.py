import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter

PATHS = {
    "traces_td1": "traces-td1.csv", 
    "reference": "reference-td1.csv",
    "day_traces": "td3/traces-day-model.csv",
    "day_prices": "td3/day-prices.csv",
    "template": "configuration-comparison-en.csv", # Ou "td3/configuration-comparison-en.csv"
    "output": "td3/configuration-table.csv"
}

COLS = {
    "qid": "question_id",
    "model": "model",
    "status": "http_status",          # ex: 200, 429, 404, ou vide/NaN si erreur réseau
    "answer": "answer",               # la valeur extraite/normalisée comparée à la référence
    "ref_answer": "reference",        # colonne réponse dans reference-td1.csv
    "in_tok": "tokens_prompt",        # ou input_tokens
    "out_tok": "tokens_completion",   # ou output_tokens (inclut déjà le reasoning sur Groq)
    "cost_native": "cost_native",     # coût réel remonté par le provider (souvent vide ou 0)
    # Colonnes de day-prices.csv :
    "price_model": "model",
    "price_in": "input_usd_per_m",
    "price_out": "output_usd_per_m",
    "price_date": "date",
    "price_source": "source"
}

# Modèles exacts de votre portefeuille (remplacez si vous avez substitué un modèle au TD1)
M_20B = "openai/gpt-oss-20b"
M_120B = "openai/gpt-oss-120b"
M_COHERE = "cohere/north-mini-code:free"
M_QWEN = "qwen/qwen3.8-27b"

# Règle de routage du TD2 (Ligne 6) :
# Adaptez cette fonction pour qu'elle reproduise EXACTEMENT votre règle du TD2 !
def td2_routing_rule(question_id, df_traces_q):
    """
    Doit retourner la liste ordonnée des modèles appelés pour cette question.
    Exemple : appel à M_20B en primaire, et fallback sur M_120B si M_20B échoue ou abstient.
    """
    primary = M_20B
    fallback = M_120B
    
    row_prim = df_traces_q[df_traces_q[COLS["model"]] == primary]
    if row_prim.empty:
        return [primary, fallback]
    
    ans = row_prim.iloc[0][COLS["answer"]]
    status = row_prim.iloc[0][COLS["status"]]
    # Si échec HTTP ou pas de réponse valide -> déclenche le fallback
    if pd.isna(ans) or str(ans).strip() == "" or str(status) != "200":
        return [primary, fallback]
    return [primary]

# ==============================================================================
# 2. FONCTIONS UTILITAIRES & RÈGLES MÉTIER (Cours 3, slides 23-29)
# ==============================================================================

def load_data():
    df_td1 = pd.read_csv(PATHS["traces_td1"])
    df_day = pd.read_csv(PATHS["day_traces"])
    df_ref = pd.read_csv(PATHS["reference"])
    df_prices = pd.read_csv(PATHS["day_prices"])
    
    # Marquer l'origine (real vs replay)
    df_td1["_nature"] = "real"
    df_day["_nature"] = "replay"
    
    df_all = pd.concat([df_td1, df_day], ignore_index=True)
    day_model_name = df_day[COLS["model"]].iloc[0]
    
    # Dictionnaire des prix : model -> dict
    prices_map = {}
    for _, r in df_prices.iterrows():
        m = str(r[COLS["price_model"]]).strip()
        p_in = r[COLS["price_in"]]
        p_out = r[COLS["price_out"]]
        if pd.notna(p_in) and pd.notna(p_out):
            prices_map[m] = {
                "in": float(p_in),
                "out": float(p_out),
                "date": str(r.get(COLS["price_date"], "")),
                "source": str(r.get(COLS["price_source"], ""))
            }
            
    # Dictionnaire des références : qid -> ref_answer
    ref_map = dict(zip(df_ref[COLS["qid"]], df_ref[COLS["ref_answer"]]))
    
    return df_all, ref_map, prices_map, day_model_name

def is_valid_answer(val):
    if pd.isna(val):
        return False
    s = str(val).strip().lower()
    return s not in ["", "none", "nan", "null", "error", "abstention"]

def normalize_val(val):
    if not is_valid_answer(val):
        return None
    return str(val).strip()

def vote_k_of_n(answers, k):
    """Vote majoritaire k parmi n : les abstentions restent dans n mais ne votent pas."""
    valid = [normalize_val(a) for a in answers if is_valid_answer(a)]
    if not valid:
        return None
    counts = Counter(valid)
    top_val, top_count = counts.most_common(1)[0]
    return top_val if top_count >= k else None

def fmt_num(val, decimals=6):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{val:.{decimals}f}".rstrip('0').rstrip('.') if decimals > 0 else str(int(val))

# ==============================================================================
# 3. CALCUL D'UNE LIGNE DE CONFIGURATION
# ==============================================================================

def evaluate_configuration(name, panel, threshold, trace_files_label, get_calls_fn, get_decision_fn, df_all, ref_map, prices_map):
    qids = sorted(ref_map.keys())
    assert len(qids) == 20, f"Attendu 20 questions, trouvé {len(qids)}"
    
    attempts = 0
    access_failures = 0
    known_usage_attempts = 0
    costed_attempts = 0
    
    total_in_tokens = 0
    total_out_tokens = 0
    
    known_cost_sum = 0.0
    has_uncosted_call = False
    has_network_error_no_status = False
    
    natures = set()
    used_price_dates = set()
    used_price_sources = set()
    missing_price_models = set()
    
    actual_spend_sum = 0.0
    actual_spend_known = True
    actual_evidences = set()
    
    correct = 0
    incorrect = 0
    abstentions = 0
    
    for qid in qids:
        df_q = df_all[df_all[COLS["qid"]] == qid]
        called_models = get_calls_fn(qid, df_q)
        
        q_answers = []
        for m in called_models:
            rows = df_q[df_q[COLS["model"]] == m]
            if rows.empty:
                raise ValueError(f"Trace manquante pour question={qid}, modèle={m}")
            
            # Si plusieurs retries existent dans le CSV pour (qid, m), on itère sur toutes les lignes
            for _, row in rows.iterrows():
                attempts += 1
                natures.add(row["_nature"])
                
                status = row.get(COLS["status"], np.nan)
                in_tok = row.get(COLS["in_tok"], np.nan)
                out_tok = row.get(COLS["out_tok"], np.nan)
                
                # Vérifier si échec d'accès (refusé avant toute réponse -> pas de compteurs de tokens)
                has_tokens = pd.notna(in_tok) and pd.notna(out_tok)
                status_str = str(status).strip() if pd.notna(status) else ""
                
                if not has_tokens or (status_str != "" and status_str != "200"):
                    access_failures += 1
                    if status_str == "":
                        # Erreur réseau sans statut HTTP -> coût N/A selon slide 24
                        has_network_error_no_status = True
                    else:
                        actual_evidences.add(f"HTTP {status_str}")
                else:
                    # Appel ayant retourné une réponse avec compteurs de tokens
                    known_usage_attempts += 1
                    i_tok = int(in_tok)
                    o_tok = int(out_tok)
                    total_in_tokens += i_tok
                    total_out_tokens += o_tok
                    
                    # Coût API équivalent
                    if m in prices_map:
                        costed_attempts += 1
                        p = prices_map[m]
                        call_cost = (i_tok * p["in"] + o_tok * p["out"]) / 1_000_000.0
                        known_cost_sum += call_cost
                        used_price_dates.add(p["date"])
                        used_price_sources.add(p["source"])
                    else:
                        has_uncosted_call = True
                        missing_price_models.add(m)
                        
                    # Dépense réelle (actual_spend)
                    c_nat = row.get(COLS["cost_native"], np.nan)
                    if pd.notna(c_nat) and str(c_nat).strip() != "":
                        actual_spend_sum += float(c_nat)
                        actual_evidences.add("cost_native")
                    elif ":free" in m:
                        actual_evidences.add("free route (:free)")
                    else:
                        actual_spend_known = False
                        
            # On garde la dernière tentative du modèle pour le vote/décision de la question
            q_answers.append(rows.iloc[-1][COLS["answer"]])
            
        # Évaluation de la réponse de la configuration sur la question
        final_ans = get_decision_fn(q_answers)
        ref_ans = normalize_val(ref_map[qid])
        
        if final_ans is None:
            abstentions += 1
        elif final_ans == ref_ans:
            correct += 1
        else:
            incorrect += 1

    assert correct + incorrect + abstentions == 20, "La somme des issues doit faire 20 !"
    
    # Nature
    if natures == {"real"}:
        nature_str = "real"
    elif natures == {"replay"}:
        nature_str = "replay"
    else:
        nature_str = "real + replay"
        
    # Coverage
    if known_usage_attempts > 0:
        cov_pct = (costed_attempts / known_usage_attempts) * 100
        coverage_str = f"{costed_attempts}/{known_usage_attempts} ({cov_pct:.1f}%)"
    else:
        coverage_str = "N/A"
        
    # Coûts API équivalents
    if has_uncosted_call or has_network_error_no_status or known_usage_attempts == 0:
        api_eq_total = "N/A"
        api_eq_per_q = "N/A"
        known_sub = f"{known_cost_sum:.6f}" if costed_attempts > 0 else "0"
    else:
        api_eq_total = f"{known_cost_sum:.6f}"
        api_eq_per_q = f"{(known_cost_sum / 20.0):.6f}"
        known_sub = ""
        
    # Coût réel
    if actual_spend_known:
        act_spend = f"{actual_spend_sum:.6f}"
        act_evid = "; ".join(sorted(actual_evidences)) if actual_evidences else "0"
    else:
        act_spend = "N/A"
        act_evid = "missing cost_native on paid route"
        
    # Limitations automatiques
    lims = []
    if missing_price_models:
        lims.append(f"No paid route price for {', '.join(sorted(missing_price_models))}")
    if "replay" in nature_str:
        lims.append("Includes replayed trace counters")
    if access_failures > 0:
        lims.append(f"{access_failures} access failure(s)")
        
    return {
        "configuration": name,
        "panel": panel,
        "threshold": threshold,
        "nature": nature_str,
        "attempts": attempts,
        "access_failures": access_failures,
        "known_usage_attempts": known_usage_attempts,
        "costed_attempts": costed_attempts,
        "coverage": coverage_str,
        "input_tokens": total_in_tokens,
        "output_tokens": total_out_tokens,
        "api_equivalent_usd_ex_tax": api_eq_total,
        "known_subtotal_usd_ex_tax": known_sub,
        "api_equivalent_per_question_usd_ex_tax": api_eq_per_q,
        "actual_spend_usd_ex_tax": act_spend,
        "actual_spend_evidence": act_evid,
        "correct": correct,
        "incorrect": incorrect,
        "abstentions": abstentions,
        "price_date": "; ".join(sorted(used_price_dates)) if used_price_dates else "N/A",
        "price_source": "; ".join(sorted(used_price_sources)) if used_price_sources else "N/A",
        "trace_file": trace_files_label,
        "limitations": "; ".join(lims) if lims else "Batch of 20 test questions only"
    }

# ==============================================================================
# 4. EXÉCUTION DES 6 CONFIGURATIONS + CALCUL MANUEL POUR README.md
# ==============================================================================

def print_manual_calculation(df_all, prices_map):
    """Affiche un calcul manuel complet sur 1 appel pour le copier-coller dans td3/README.md."""
    paid_models = list(prices_map.keys())
    sub = df_all[(df_all[COLS["model"]].isin(paid_models)) & (df_all[COLS["in_tok"]].notna())]
    if sub.empty:
        return
    row = sub.iloc[0]
    m = row[COLS["model"]]
    qid = row[COLS["qid"]]
    i_tok = int(row[COLS["in_tok"]])
    o_tok = int(row[COLS["out_tok"]])
    p = prices_map[m]
    cost = (i_tok * p["in"] + o_tok * p["out"]) / 1_000_000.0
    
    print("\n" + "="*70)
    print("CALCUL MANUEL D'UN APPEL (À copier dans td3/README.md)")
    print("="*70)
    print(f"- Question ID   : {qid}")
    print(f"- Modèle        : {m}")
    print(f"- Tokens entrée : {i_tok}")
    print(f"- Tokens sortie : {o_tok}")
    print(f"- Prix entrée   : {p['in']} USD / 1M tokens (date: {p['date']}, source: {p['source']})")
    print(f"- Prix sortie   : {p['out']} USD / 1M tokens")
    print(f"- Formule       : ({i_tok} * {p['in']} + {o_tok} * {p['out']}) / 1,000,000")
    print(f"- Résultat      : {cost:.8f} USD ex-tax")
    print("="*70 + "\n")

def main():
    df_all, ref_map, prices_map, day_model = load_data()
    
    configs = [
        evaluate_configuration(
            name="1_gpt_oss_20b_alone",
            panel=M_20B,
            threshold="1 of 1",
            trace_files_label=PATHS["traces_td1"],
            get_calls_fn=lambda q, df: [M_20B],
            get_decision_fn=lambda ans: normalize_val(ans[0]),
            df_all=df_all, ref_map=ref_map, prices_map=prices_map
        ),
        evaluate_configuration(
            name="2_gpt_oss_120b_alone",
            panel=M_120B,
            threshold="1 of 1",
            trace_files_label=PATHS["traces_td1"],
            get_calls_fn=lambda q, df: [M_120B],
            get_decision_fn=lambda ans: normalize_val(ans[0]),
            df_all=df_all, ref_map=ref_map, prices_map=prices_map
        ),
        evaluate_configuration(
            name="3_day_model_alone",
            panel=day_model,
            threshold="1 of 1",
            trace_files_label=PATHS["day_traces"],
            get_calls_fn=lambda q, df: [day_model],
            get_decision_fn=lambda ans: normalize_val(ans[0]),
            df_all=df_all, ref_map=ref_map, prices_map=prices_map
        ),
        evaluate_configuration(
            name="4_quorum_2_of_3_td2",
            panel=f"{M_120B}, {M_COHERE}, {M_QWEN}",
            threshold="2 of 3",
            trace_files_label=PATHS["traces_td1"],
            get_calls_fn=lambda q, df: [M_120B, M_COHERE, M_QWEN],
            get_decision_fn=lambda ans: vote_k_of_n(ans, k=2),
            df_all=df_all, ref_map=ref_map, prices_map=prices_map
        ),
        evaluate_configuration(
            name="5_quorum_2_of_3_day",
            panel=f"{M_120B}, {M_20B}, {day_model}",
            threshold="2 of 3",
            trace_files_label=f"{PATHS['traces_td1']}; {PATHS['day_traces']}",
            get_calls_fn=lambda q, df: [M_120B, M_20B, day_model],
            get_decision_fn=lambda ans: vote_k_of_n(ans, k=2),
            df_all=df_all, ref_map=ref_map, prices_map=prices_map
        ),
        evaluate_configuration(
            name="6_routing_rule_td2",
            panel="Dynamic (TD2 routing rule)",
            threshold="routing",
            trace_files_label=PATHS["traces_td1"],
            get_calls_fn=td2_routing_rule,
            get_decision_fn=lambda ans: normalize_val(ans[-1]),
            df_all=df_all, ref_map=ref_map, prices_map=prices_map
        ),
        evaluate_configuration(
            name="7_quorum_3_of_5_all",
            panel=f"{M_120B}, {M_20B}, {M_COHERE}, {M_QWEN}, {day_model}",
            threshold="3 of 5",
            trace_files_label=f"{PATHS['traces_td1']}; {PATHS['day_traces']}",
            get_calls_fn=lambda q, df: [M_120B, M_20B, M_COHERE, M_QWEN, day_model],
            get_decision_fn=lambda ans: vote_k_of_n(ans, k=3),
            df_all=df_all, ref_map=ref_map, prices_map=prices_map
        ),
    ]
    
    df_out = pd.DataFrame(configs)
    
    if Path(PATHS["template"]).exists():
        tpl_cols = list(pd.read_csv(PATHS["template"]).columns)
        for c in tpl_cols:
            if c not in df_out.columns:
                df_out[c] = ""
        df_out = df_out[tpl_cols]
        
    Path(PATHS["output"]).parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(PATHS["output"], index=False)
    print(f"Tableau généré avec succès dans : {PATHS['output']}")
    print(df_out[["configuration", "attempts", "coverage", "api_equivalent_per_question_usd_ex_tax", "correct", "incorrect", "abstentions"]].to_string(index=False))
    
    print_manual_calculation(df_all, prices_map)

if __name__ == "__main__":
    main()