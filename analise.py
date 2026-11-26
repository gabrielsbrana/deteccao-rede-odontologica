"""
Pipeline de análise sobre a base simulada:
  1. Indicadores de sinistro, utilização, glosa e prevenção (governança de KPIs)
  2. Detecção de dentistas fora do padrão: regras + z-score robusto por pares + Isolation Forest
  3. Análise de relação corretor x dentista (lift sobre o esperado)
  4. Avaliação contra os padrões injetados (precision@k) e impacto financeiro estimado

Saída: out/*.csv e out/resumo.json
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

BASE = Path(__file__).parent
DATA, OUT = BASE / "data", BASE / "out"
OUT.mkdir(exist_ok=True)

proc = pd.read_parquet(DATA / "procedimentos.parquet")
benef = pd.read_parquet(DATA / "beneficiarios.parquet")
dent = pd.read_parquet(DATA / "dentistas.parquet")
receita = pd.read_parquet(DATA / "receita.parquet")

GRUPO_PREVENTIVO = {"Prevenção"}

# =========================================================== 1. INDICADORES
def indicadores(df, rec, chaves):
    g = df.groupby(chaves).agg(
        custo=("valor_pago", "sum"),
        valor_informado=("valor_informado", "sum"),
        valor_glosado=("valor_informado", lambda s: s[df.loc[s.index, "glosado"]].sum()),
        guias=("id_guia", "nunique"),
        itens=("cd_proc", "size"),
        itens_preventivos=("grupo", lambda s: s.isin(GRUPO_PREVENTIVO).sum()),
    ).reset_index()
    r = rec.groupby(chaves)[["vidas", "receita"]].sum().reset_index()
    g = g.merge(r, on=chaves, how="left")
    g["sinistralidade"] = g.custo / g.receita
    g["custo_por_vida_mes"] = g.custo / g.vidas
    g["guias_por_mil_vidas"] = 1000 * g.guias / g.vidas
    g["taxa_glosa"] = g.valor_glosado / g.valor_informado
    g["pct_preventivo"] = g.itens_preventivos / g.itens
    return g

kpi_mes_seg = indicadores(proc, receita, ["competencia", "segmento"])
kpi_seg = indicadores(proc, receita, ["segmento"])
proc["_tot"] = "Total"
rec_tot = receita.assign(_tot="Total")
kpi_total = indicadores(proc, rec_tot, ["_tot"]).drop(columns="_tot")
kpi_mes_total = indicadores(proc, rec_tot, ["competencia", "_tot"]).drop(columns="_tot")
custo_grupo = proc.groupby("grupo").valor_pago.sum().sort_values(ascending=False).reset_index()
custo_grupo["participacao"] = custo_grupo.valor_pago / custo_grupo.valor_pago.sum()

kpi_mes_seg.to_csv(OUT / "kpi_mes_segmento.csv", index=False)
kpi_seg.to_csv(OUT / "kpi_segmento.csv", index=False)
kpi_mes_total.to_csv(OUT / "kpi_mes_total.csv", index=False)
custo_grupo.to_csv(OUT / "custo_por_grupo.csv", index=False)

# =========================================================== 2. FEATURES POR DENTISTA
meses = sorted(proc.competencia.unique())
mes_idx = {m: i for i, m in enumerate(meses)}
proc["mi"] = proc.competencia.map(mes_idx)
proc = proc.merge(benef[["id_beneficiario", "inicio_rel"]], on="id_beneficiario", how="left")

rest = proc[proc.procedimento.str.startswith("Restauração")].sort_values("mi")
# repetição: mesma restauração, mesmo beneficiário, mesmo dente, mesmo dentista, em até 4 meses
rest = rest.assign(_prev=rest.groupby(["id_dentista", "id_beneficiario", "dente"]).mi.shift())
rest["repetida"] = (rest.mi - rest._prev).le(4) & (rest.id_guia != rest.groupby(
    ["id_dentista", "id_beneficiario", "dente"]).id_guia.shift())
endo = proc[proc.grupo == "Endodontia"]

g = proc.groupby("id_dentista")
f = pd.DataFrame({
    "guias": g.id_guia.nunique(),
    "beneficiarios": g.id_beneficiario.nunique(),
    "valor_informado": g.valor_informado.sum(),
    "itens": g.size(),
})
f["custo_por_beneficiario"] = f.valor_informado / f.beneficiarios
f["itens_por_guia"] = f.itens / f.guias
f["valor_medio_guia"] = f.valor_informado / f.guias
f["pct_preventivo"] = proc[proc.grupo.isin(GRUPO_PREVENTIVO)].groupby("id_dentista").size().reindex(f.index, fill_value=0) / f.itens
def taxa(serie_bool, chave, minimo=10):
    """Proporção por dentista, só quando há volume mínimo de casos (senão fica NaN e vira a mediana dos pares)."""
    g_ = serie_bool.groupby(chave)
    t = g_.mean().where(g_.size() >= minimo)
    return t.reindex(f.index)

f["pct_restauracao_3faces"] = taxa(rest.faces.eq(3), rest.id_dentista)
f["pct_endo_multirradicular"] = taxa(endo.procedimento.str.contains("multi"), endo.id_dentista)
f["taxa_repeticao_dente"] = taxa(rest.repetida, rest.id_dentista)
# uso precoce: guias nos 3 primeiros meses de vigência de beneficiários que entraram no período
pg = proc.drop_duplicates("id_guia")
pg = pg.assign(precoce=(pg.inicio_rel >= 0) & (pg.mi - pg.inicio_rel <= 2))
f["pct_uso_precoce"] = pg.groupby("id_dentista").precoce.mean().reindex(f.index)
# concentração de corretor: maior participação de um único corretor nos beneficiários do dentista
bc = proc.drop_duplicates(["id_dentista", "id_beneficiario"]).groupby(["id_dentista", "id_corretor"]).size()
f["concentracao_corretor"] = (bc / bc.groupby(level=0).transform("sum")).groupby(level=0).max().reindex(f.index)
f["taxa_glosa"] = proc[proc.glosado].groupby("id_dentista").valor_informado.sum().reindex(f.index, fill_value=0) / f.valor_informado

f = f.join(dent.set_index("id_dentista")[["especialidade", "uf", "padrao_injetado"]])
f = f[f.guias >= 15].copy()  # volume mínimo para comparar

# =========================================================== 3. Z-SCORE ROBUSTO POR PARES
FEATS = {  # feature: sentido suspeito (+1 alto é suspeito, -1 baixo é suspeito)
    "custo_por_beneficiario": +1, "itens_por_guia": +1, "valor_medio_guia": +1,
    "pct_preventivo": -1, "pct_restauracao_3faces": +1, "pct_endo_multirradicular": +1,
    "taxa_repeticao_dente": +1, "pct_uso_precoce": +1, "concentracao_corretor": +1,
}
ROTULO = {
    "custo_por_beneficiario": "custo por beneficiário", "itens_por_guia": "itens por guia",
    "valor_medio_guia": "valor médio da guia", "pct_preventivo": "pouca prevenção",
    "pct_restauracao_3faces": "restaurações de 3 faces", "pct_endo_multirradicular": "endodontia multirradicular",
    "taxa_repeticao_dente": "repetição no mesmo dente", "pct_uso_precoce": "uso logo após a adesão",
    "concentracao_corretor": "concentração em um corretor",
}

def z_robusto(s):
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    if not mad or np.isnan(mad):
        mad = s.std() or 1.0
    return (s - med) / mad

Z = pd.DataFrame(index=f.index)
for c, sentido in FEATS.items():
    col = f[c].fillna(f.groupby("especialidade")[c].transform("median")).fillna(0)
    Z[c] = sentido * col.groupby(f.especialidade).transform(z_robusto)
Z = Z.clip(-10, 10).fillna(0)

# =========================================================== 4. REGRAS DE NEGÓCIO
par_med = lambda c: f.groupby("especialidade")[c].transform("median")
regras = pd.DataFrame(index=f.index)
regras["Repetição no mesmo dente > 5%"] = f.taxa_repeticao_dente.fillna(0) > 0.05
regras["Restauração 3 faces > 2x os pares"] = f.pct_restauracao_3faces.fillna(0) > 2 * par_med("pct_restauracao_3faces")
regras["Endodontia multirradicular > 1,5x os pares"] = f.pct_endo_multirradicular.fillna(0) > 1.5 * par_med("pct_endo_multirradicular")
regras["Mais de 50% dos pacientes de um só corretor"] = (f.concentracao_corretor > 0.5) & (f.beneficiarios >= 20)
regras["Custo por beneficiário > 2x os pares"] = f.custo_por_beneficiario > 2 * par_med("custo_por_beneficiario")
f["regras_disparadas"] = regras.sum(axis=1)

# =========================================================== 5. ISOLATION FOREST
iso = IsolationForest(n_estimators=400, contamination="auto", random_state=42)
iso.fit(Z)
f["anomalia_if"] = -iso.score_samples(Z)  # maior = mais anômalo

# =========================================================== 6. SCORE COMBINADO + MOTIVOS
pos = Z.clip(lower=0)
f["intensidade_z"] = pos.where(pos > 3, 0).sum(axis=1)
f["score"] = (
    0.4 * f.anomalia_if.rank(pct=True)
    + 0.4 * f.intensidade_z.rank(pct=True)
    + 0.2 * (f.regras_disparadas / regras.shape[1])
)
f["score_risco"] = (100 * f.score.rank(pct=True)).round(0).astype(int)

def motivos(idx):
    z = Z.loc[idx]
    top = z[z > 3].sort_values(ascending=False).head(3)
    partes = [f"{ROTULO[k]} ({v:.0f}σ acima dos pares)" if k != "pct_preventivo" else f"{ROTULO[k]} ({v:.0f}σ abaixo dos pares)"
              for k, v in top.items()]
    return "; ".join(partes) if partes else "combinação atípica de indicadores"

f["motivos"] = [motivos(i) for i in f.index]
f["regras"] = regras.apply(lambda r: "; ".join(r.index[r]), axis=1)

# impacto: custo acima da mediana dos pares, só quando positivo
f["custo_acima_pares"] = ((f.custo_por_beneficiario - par_med("custo_por_beneficiario")) * f.beneficiarios).clip(lower=0)

ranking = f.sort_values("score", ascending=False).reset_index()
ranking.insert(0, "posicao", range(1, len(ranking) + 1))

# =========================================================== 7. AVALIAÇÃO
rotulados = (f.padrao_injetado != "").sum()
def precision_at(df, col, k):
    top = df.sort_values(col, ascending=False).head(k)
    return (top.padrao_injetado != "").mean()

K = int(rotulados)
aval = {
    "dentistas_avaliados": int(len(f)),
    "anomalos_injetados_avaliaveis": K,
    "precision_at_k_modelo": round(precision_at(f, "score", K), 3),
    "precision_at_k_so_custo_total": round(precision_at(f, "valor_informado", K), 3),
    "precision_at_k_so_isolation_forest": round(precision_at(f, "anomalia_if", K), 3),
    "precision_at_k_so_regras": round(precision_at(f.assign(r=f.regras_disparadas + 1e-6 * f.custo_por_beneficiario), "r", K), 3),
    "recall_top_50": round((f.sort_values("score", ascending=False).head(50).padrao_injetado != "").sum() / K, 3),
}
top_k = ranking.head(K)
aval["padroes_encontrados_top_k"] = top_k[top_k.padrao_injetado != ""].padrao_injetado.value_counts().to_dict()
aval["custo_acima_pares_top_k"] = round(float(top_k.custo_acima_pares.sum()), 2)
aval["pct_dentistas_para_auditar"] = round(K / len(f), 3)

# =========================================================== 8. CORRETOR x DENTISTA
# Foco em adesões novas (contratos que começaram no período): esquema típico de conluio.
novos = proc[proc.inicio_rel >= 0]
bd = novos.drop_duplicates(["id_corretor", "id_dentista", "id_beneficiario"])
par = bd.groupby(["id_corretor", "id_dentista"]).size().rename("beneficiarios").reset_index()
par = par.merge(dent[["id_dentista", "uf", "padrao_injetado"]], on="id_dentista")
tot_cor = par.groupby("id_corretor").beneficiarios.transform("sum")
# participação "normal" de cada dentista na sua UF, medida em toda a carteira
todos = proc.drop_duplicates(["id_dentista", "id_beneficiario"]).groupby(["uf", "id_dentista"]).size()
share_normal = (todos / todos.groupby(level=0).transform("sum")).droplevel(0)
par["esperado"] = tot_cor * par.id_dentista.map(share_normal)
par["lift"] = par.beneficiarios / par.esperado
custo_par = novos.groupby(["id_corretor", "id_dentista"]).valor_informado.sum().rename("valor").reset_index()
par = par.merge(custo_par, on=["id_corretor", "id_dentista"])
par["custo_por_beneficiario"] = par.valor / par.beneficiarios
suspeitos = par[(par.lift >= 3) & (par.beneficiarios >= 10)].sort_values("valor", ascending=False)
suspeitos.to_csv(OUT / "pares_corretor_dentista_suspeitos.csv", index=False)
aval["pares_corretor_dentista_suspeitos"] = int(len(suspeitos))
aval["pares_suspeitos_no_anel"] = int((suspeitos.padrao_injetado == "Conluio com corretor").sum())

# Visão por corretor: custo por vida das adesões novas e concentração em poucos dentistas
vidas_cor = benef[benef.inicio_rel >= 0].groupby("id_corretor").size().rename("vidas_novas")
cor = novos.groupby("id_corretor").agg(valor=("valor_informado", "sum"))
top3 = novos.groupby(["id_corretor", "id_dentista"]).valor_informado.sum().groupby(level=0).apply(
    lambda s: s.nlargest(3).sum() / s.sum())
cor = cor.join(vidas_cor).join(top3.rename("pct_custo_top3_dentistas"))
cor["custo_por_vida_nova"] = cor.valor / cor.vidas_novas
cor = cor[cor.vidas_novas >= 20]
cor["x_mediana"] = cor.custo_por_vida_nova / cor.custo_por_vida_nova.median()
cor = cor.sort_values("x_mediana", ascending=False)
cor.reset_index().to_csv(OUT / "corretores_adesoes_novas.csv", index=False)

# =========================================================== SAÍDAS
cols = ["posicao", "id_dentista", "especialidade", "uf", "score_risco", "guias", "beneficiarios",
        "custo_por_beneficiario", "custo_acima_pares", "regras_disparadas", "motivos", "regras", "padrao_injetado"]
ranking[cols].to_csv(OUT / "ranking_dentistas.csv", index=False)
f.reset_index().to_csv(OUT / "features_dentistas.csv", index=False)

resumo = {
    "kpi_total": kpi_total.round(4).to_dict(orient="records")[0],
    "kpi_segmento": kpi_seg.round(4).to_dict(orient="records"),
    "avaliacao": aval,
}
(OUT / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2, default=float))
print(json.dumps(resumo, ensure_ascii=False, indent=2, default=float))
print(ranking[cols].head(30).to_string())
