"""Exporta os resultados de out/ como JSON {rows, meta} para o painel (cada arquivo leva o código que o gerou)."""
from pathlib import Path
import json
import pandas as pd

BASE = Path(__file__).parent
OUT, PAINEL = BASE / "out", BASE / "painel"
PAINEL.mkdir(exist_ok=True)
codigo = {n: (BASE / n).read_text() for n in ["gerar_base.py", "analise.py", "exportar_painel.py"]}


def salvar(nome, df, entrada):
    df = df.astype(object).where(pd.notna(df), None)
    meta = [
        {"label": "Dados", "value": "Simulados (estrutura das guias odontológicas TISS); não são dados reais"},
        {"label": "Entrada", "value": entrada},
        {"label": "gerar_base.py", "value": codigo["gerar_base.py"], "type": "code", "lang": "python"},
        {"label": "analise.py", "value": codigo["analise.py"], "type": "code", "lang": "python"},
        {"label": "exportar_painel.py", "value": codigo["exportar_painel.py"], "type": "code", "lang": "python"},
    ]
    (PAINEL / f"{nome}.json").write_text(json.dumps({"rows": df.to_dict(orient="records"), "meta": meta},
                                                     ensure_ascii=False, default=float))


r2 = lambda s: s.astype(float).round(4)

# KPIs por mês e segmento
k = pd.read_csv(OUT / "kpi_mes_segmento.csv")
kt = pd.read_csv(OUT / "kpi_mes_total.csv").assign(segmento="Total")
km = pd.concat([k, kt])[["competencia", "segmento", "sinistralidade", "custo", "receita", "vidas",
                         "guias_por_mil_vidas", "taxa_glosa", "pct_preventivo"]]
for c in ["sinistralidade", "taxa_glosa", "pct_preventivo", "guias_por_mil_vidas"]:
    km[c] = r2(km[c])
km["custo"] = km.custo.round(2)
salvar("kpi_mensal", km.sort_values(["segmento", "competencia"]), "out/kpi_mes_segmento.csv, out/kpi_mes_total.csv")

# KPIs por segmento + total
resumo = json.loads((OUT / "resumo.json").read_text())
ks = pd.DataFrame(resumo["kpi_segmento"] + [{**resumo["kpi_total"], "segmento": "Total"}])
ks = ks[["segmento", "sinistralidade", "custo", "receita", "vidas", "custo_por_vida_mes", "guias_por_mil_vidas",
         "taxa_glosa", "pct_preventivo"]]
ks["vidas_medias_mes"] = (ks.vidas / 12).round(0)
for c in ["sinistralidade", "taxa_glosa", "pct_preventivo", "custo_por_vida_mes", "guias_por_mil_vidas"]:
    ks[c] = r2(ks[c])
salvar("kpi_segmento", ks, "out/resumo.json")

# Ranking (top 30)
rk = pd.read_csv(OUT / "ranking_dentistas.csv").head(30)
rk["custo_por_beneficiario"] = rk.custo_por_beneficiario.round(2)
rk["custo_acima_pares"] = rk.custo_acima_pares.round(2)
rk["padrao_injetado"] = rk.padrao_injetado.fillna("—")
salvar("ranking", rk, "out/ranking_dentistas.csv")

# Avaliação por método
a = resumo["avaliacao"]
av = pd.DataFrame([
    {"metodo": "Modelo combinado", "precisao": a["precision_at_k_modelo"]},
    {"metodo": "Só Isolation Forest", "precisao": a["precision_at_k_so_isolation_forest"]},
    {"metodo": "Só regras de negócio", "precisao": a["precision_at_k_so_regras"]},
    {"metodo": "Maior custo total", "precisao": a["precision_at_k_so_custo_total"]},
])
salvar("avaliacao", av, "out/resumo.json")

ind = pd.DataFrame([{
    "dentistas_avaliados": a["dentistas_avaliados"],
    "k": a["anomalos_injetados_avaliaveis"],
    "pct_dentistas_para_auditar": a["pct_dentistas_para_auditar"],
    "precisao_modelo": a["precision_at_k_modelo"],
    "recall_top_50": a["recall_top_50"],
    "custo_acima_pares_top_k": round(a["custo_acima_pares_top_k"], 2),
    "pares_suspeitos": a["pares_corretor_dentista_suspeitos"],
    "pares_suspeitos_no_anel": a["pares_suspeitos_no_anel"],
}])
salvar("indicadores_modelo", ind, "out/resumo.json")

# Pares corretor x dentista
p = pd.read_csv(OUT / "pares_corretor_dentista_suspeitos.csv")
p["par"] = p.id_corretor + " → " + p.id_dentista
p = p[["par", "id_corretor", "id_dentista", "uf", "beneficiarios", "esperado", "lift", "valor", "custo_por_beneficiario"]]
p["esperado"] = p.esperado.round(1)
p["lift"] = p.lift.round(1)
p["custo_por_beneficiario"] = p.custo_por_beneficiario.round(2)
salvar("pares_corretor", p, "out/pares_corretor_dentista_suspeitos.csv")

for f in sorted(PAINEL.glob("*.json")):
    print(f.name, f.stat().st_size)

# Todos os dentistas avaliados (para o gráfico de dispersão custo x score)
fd = pd.read_csv(OUT / "features_dentistas.csv")
rk_all = pd.read_csv(OUT / "ranking_dentistas.csv")[["id_dentista", "posicao", "score_risco"]]
fd = fd.drop(columns=["score_risco"], errors="ignore").merge(rk_all, on="id_dentista")
fd = fd[["id_dentista", "especialidade", "uf", "guias", "beneficiarios", "valor_informado",
         "custo_por_beneficiario", "score_risco", "posicao", "padrao_injetado"]]
fd["valor_informado"] = fd.valor_informado.round(2)
fd["custo_por_beneficiario"] = fd.custo_por_beneficiario.round(2)
fd["padrao_injetado"] = fd.padrao_injetado.fillna("—")
salvar("dentistas", fd.sort_values("posicao"), "out/features_dentistas.csv, out/ranking_dentistas.csv")
print("dentistas", len(fd))
