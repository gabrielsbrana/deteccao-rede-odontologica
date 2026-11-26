"""
Gera uma base SIMULADA de procedimentos odontológicos com a estrutura das
guias de tratamento odontológico (GTO) do padrão TISS: guia, beneficiário,
dentista executante, procedimento, dente/face, quantidade, valor, glosa.

Os dados são fictícios. Alguns dentistas recebem padrões anômalos de forma
proposital (rótulo `padrao_injetado`) para que o pipeline de detecção possa
ser avaliado.

Saída: data/*.parquet
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)
OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

MESES = pd.period_range("2025-12", "2026-11", freq="M")

# ---------------------------------------------------------------- tabela de procedimentos
# Valores ilustrativos de uma tabela de operadora (R$)
PROC = pd.DataFrame([
    # nome,                               grupo,          valor, usa_dente
    ("Consulta odontológica inicial",     "Diagnóstico",   45,  False),
    ("Radiografia periapical",            "Radiologia",    18,  True),
    ("Radiografia panorâmica",            "Radiologia",    55,  False),
    ("Profilaxia (polimento coronário)",  "Prevenção",     40,  False),
    ("Aplicação tópica de flúor",         "Prevenção",     20,  False),
    ("Orientação de higiene bucal",       "Prevenção",     15,  False),
    ("Raspagem supragengival",            "Periodontia",   60,  False),
    ("Raspagem subgengival por sextante", "Periodontia",   85,  False),
    ("Restauração resina 1 face",         "Dentística",    70,  True),
    ("Restauração resina 2 faces",        "Dentística",    90,  True),
    ("Restauração resina 3 faces",        "Dentística",   115,  True),
    ("Tratamento endodôntico unirradicular", "Endodontia", 280, True),
    ("Tratamento endodôntico birradicular",  "Endodontia", 380, True),
    ("Tratamento endodôntico multirradicular", "Endodontia", 520, True),
    ("Exodontia simples",                 "Cirurgia",      90,  True),
    ("Exodontia de dente incluso",        "Cirurgia",     220,  True),
    ("Coroa provisória",                  "Prótese",      120,  True),
    ("Coroa total metalocerâmica",        "Prótese",      650,  True),
    ("Manutenção ortodôntica",            "Ortodontia",    95,  False),
], columns=["procedimento", "grupo", "valor_tabela", "usa_dente"])
PROC["cd_proc"] = [f"P{i:03d}" for i in range(1, len(PROC) + 1)]
P = PROC.set_index("procedimento")

DENTES = [d for q in (1, 2, 3, 4) for d in range(q * 10 + 1, q * 10 + 9)]
POSTERIORES = [d for d in DENTES if d % 10 >= 4]

# ---------------------------------------------------------------- estrutura comercial
UFS = ["SP", "RJ", "MG", "CE", "BA", "PE", "PR", "RS"]
UF_W = np.array([.34, .14, .12, .09, .08, .08, .08, .07])

N_CORRETORES = 120
corretores = pd.DataFrame({
    "id_corretor": [f"COR{i:04d}" for i in range(N_CORRETORES)],
    "uf": rng.choice(UFS, N_CORRETORES, p=UF_W),
})

SEGMENTOS = {
    #              contratos, vidas/contrato (média), mensalidade R$, prob. de visita/mês
    "Corporativo": (120,  420, 17.0, 0.040),
    "PME":         (4500,  7,  26.0, 0.031),
    "Individual":  (11000, 1,  44.0, 0.049),
}

contratos, benefs = [], []
for seg, (n_ct, vidas, mens, _) in SEGMENTOS.items():
    for i in range(n_ct):
        cid = f"{seg[:3].upper()}{i:05d}"
        cor = corretores.sample(1, random_state=int(rng.integers(1e9))).iloc[0]
        n = max(1, int(rng.poisson(vidas)))
        contratos.append((cid, seg, cor.id_corretor, cor.uf, mens))
        inicio = rng.choice(np.arange(-36, 1))  # meses antes de dez/2025
        for _ in range(n):
            benefs.append((cid, seg, cor.id_corretor, cor.uf, int(inicio)))

contratos = pd.DataFrame(contratos, columns=["id_contrato", "segmento", "id_corretor", "uf", "mensalidade"])
benef = pd.DataFrame(benefs, columns=["id_contrato", "segmento", "id_corretor", "uf", "inicio_rel"])
benef["id_beneficiario"] = [f"B{i:06d}" for i in range(len(benef))]
benef["propensao"] = rng.gamma(shape=1.2, scale=1 / 1.2, size=len(benef))  # heterogeneidade de uso

# ---------------------------------------------------------------- rede credenciada
ESPEC = ["Clínico Geral", "Endodontia", "Periodontia", "Prótese", "Cirurgia", "Odontopediatria", "Ortodontia"]
ESPEC_W = np.array([.55, .12, .08, .08, .07, .06, .04])
N_DENT = 700
dent = pd.DataFrame({
    "id_dentista": [f"D{i:04d}" for i in range(N_DENT)],
    "especialidade": rng.choice(ESPEC, N_DENT, p=ESPEC_W),
    "uf": rng.choice(UFS, N_DENT, p=UF_W),
    "atratividade": rng.lognormal(0, 0.6, N_DENT),
})

# ---------------------------------------------------------------- padrões anômalos (rótulos)
dent["padrao_injetado"] = ""
cg = dent.index[dent.especialidade == "Clínico Geral"].to_numpy().copy()
endo = dent.index[dent.especialidade == "Endodontia"].to_numpy()
rng.shuffle(cg)
pick = iter(cg)
for _ in range(8):
    dent.loc[next(pick), "padrao_injetado"] = "Superutilização"
for _ in range(5):
    dent.loc[next(pick), "padrao_injetado"] = "Upcoding (restaurações)"
for _ in range(5):
    dent.loc[next(pick), "padrao_injetado"] = "Repetição no mesmo dente"
for i in rng.choice(endo, 3, replace=False):
    dent.loc[i, "padrao_injetado"] = "Upcoding (endodontia)"

# Anel de conluio: 2 corretores + 6 dentistas na mesma UF
UF_ANEL = "CE"
anel_cor = corretores.index[corretores.uf == UF_ANEL][:2]
corretores["anel"] = False
corretores.loc[anel_cor, "anel"] = True
cand = dent.index[(dent.uf == UF_ANEL) & (dent.padrao_injetado == "") & (dent.especialidade == "Clínico Geral")]
anel_dent = rng.choice(cand, 6, replace=False)
dent.loc[anel_dent, "padrao_injetado"] = "Conluio com corretor"
ANEL_COR_IDS = set(corretores.loc[anel_cor, "id_corretor"])
ANEL_DENT_IDS = list(dent.loc[anel_dent, "id_dentista"])

# Contratos PME novos ligados ao anel (vidas recentes, uso alto e concentrado)
extra = []
for j in range(40):
    cid = f"PME9{j:04d}"
    cor = corretores.loc[rng.choice(anel_cor)]
    contratos.loc[len(contratos)] = (cid, "PME", cor.id_corretor, UF_ANEL, 26.0)
    ini = int(rng.integers(0, 6))  # entra entre dez/25 e mai/26
    for _ in range(int(rng.integers(4, 10))):
        extra.append((cid, "PME", cor.id_corretor, UF_ANEL, ini))
extra = pd.DataFrame(extra, columns=["id_contrato", "segmento", "id_corretor", "uf", "inicio_rel"])
extra["id_beneficiario"] = [f"B9{i:05d}" for i in range(len(extra))]
extra["propensao"] = 6.0
benef = pd.concat([benef, extra], ignore_index=True)
benef["anel"] = benef.id_corretor.isin(ANEL_COR_IDS) & benef.id_contrato.str.startswith("PME9")

# ---------------------------------------------------------------- escolha do dentista
dent_by_uf = {uf: g for uf, g in dent.groupby("uf")}


def escolher_dentista(uf, espec=None, n=1):
    g = dent_by_uf[uf]
    if espec is not None:
        g2 = g[g.especialidade == espec]
        g = g2 if len(g2) else g
    w = g.atratividade.to_numpy()
    return rng.choice(g.id_dentista.to_numpy(), n, p=w / w.sum())


benef["dentista_ref"] = ""
for uf, idx in benef.groupby("uf").groups.items():
    g = dent_by_uf[uf]
    g = g[g.especialidade.isin(["Clínico Geral", "Odontopediatria"])]
    w = g.atratividade.to_numpy()
    benef.loc[idx, "dentista_ref"] = rng.choice(g.id_dentista.to_numpy(), len(idx), p=w / w.sum())
benef.loc[benef.anel, "dentista_ref"] = rng.choice(ANEL_DENT_IDS, benef.anel.sum())

# ---------------------------------------------------------------- simulação das guias
DPAD = dent.set_index("id_dentista")
linhas = []
gid = 0
ultimo_dente = {}  # (benef, dente) -> mês do último procedimento restaurador


def item(guia, mes, b, d, proc, dente=None, face=None):
    linhas.append((guia, str(mes), b.id_beneficiario, d, proc, dente, face))


retornos = {}  # mês -> lista de (beneficiário, dentista, dente)
for mi, mes in enumerate(MESES):
    for b, d, dente in retornos.pop(mi, []):
        gid += 1
        guia = f"G{gid:07d}"
        item(guia, mes, b, d, "Consulta odontológica inicial")
        item(guia, mes, b, d, "Restauração resina 2 faces", dente, 2)
        if rng.random() < 0.5:
            item(guia, mes, b, d, "Radiografia periapical", dente)
    ativos = benef[benef.inicio_rel <= mi]
    seg_p = ativos.segmento.map({s: v[3] for s, v in SEGMENTOS.items()}).to_numpy()
    p = np.clip(seg_p * ativos.propensao.to_numpy(), 0, 0.95)
    visitam = ativos[rng.random(len(ativos)) < p]
    for b in visitam.itertuples():
        gid += 1
        guia = f"G{gid:07d}"
        d = b.dentista_ref
        padrao = DPAD.at[d, "padrao_injetado"]
        r = rng.random()
        # episódio clínico
        if r < 0.70:
            item(guia, mes, b, d, "Consulta odontológica inicial")
            if rng.random() < 0.55:
                item(guia, mes, b, d, "Profilaxia (polimento coronário)")
                if rng.random() < 0.5:
                    item(guia, mes, b, d, "Aplicação tópica de flúor")
                if rng.random() < 0.3:
                    item(guia, mes, b, d, "Orientação de higiene bucal")
            if rng.random() < 0.25:
                item(guia, mes, b, d, "Raspagem supragengival")
            n_rest = rng.choice([0, 0, 1, 1, 2, 3])
            for _ in range(n_rest):
                dente = int(rng.choice(DENTES))
                faces = rng.choice([1, 2, 3], p=[.55, .32, .13])
                item(guia, mes, b, d, f"Restauração resina {faces} face" + ("s" if faces > 1 else ""), dente, faces)
                ultimo_dente[(b.id_beneficiario, dente)] = mi
                if rng.random() < 0.4:
                    item(guia, mes, b, d, "Radiografia periapical", dente)
        elif r < 0.82:
            # encaminha para endodontia
            de = escolher_dentista(b.uf, "Endodontia")[0]
            dente = int(rng.choice(DENTES))
            tipo = "uni" if dente % 10 <= 3 else ("bi" if dente % 10 <= 5 else "multi")
            nome = {"uni": "Tratamento endodôntico unirradicular", "bi": "Tratamento endodôntico birradicular",
                    "multi": "Tratamento endodôntico multirradicular"}[tipo]
            if DPAD.at[de, "padrao_injetado"] == "Upcoding (endodontia)" and rng.random() < 0.75:
                nome = "Tratamento endodôntico multirradicular"
            item(guia, mes, b, de, nome, dente)
            for _ in range(rng.choice([1, 2])):
                item(guia, mes, b, de, "Radiografia periapical", dente)
            d = de
        elif r < 0.89:
            dc = escolher_dentista(b.uf, "Cirurgia")[0]
            dente = int(rng.choice(DENTES))
            nome = "Exodontia de dente incluso" if dente % 10 == 8 and rng.random() < 0.7 else "Exodontia simples"
            item(guia, mes, b, dc, nome, dente)
            item(guia, mes, b, dc, "Radiografia panorâmica" if nome.endswith("incluso") else "Radiografia periapical", dente)
        elif r < 0.94:
            dp = escolher_dentista(b.uf, "Periodontia")[0]
            item(guia, mes, b, dp, "Consulta odontológica inicial")
            for _ in range(rng.choice([1, 2, 3])):
                item(guia, mes, b, dp, "Raspagem subgengival por sextante")
        elif r < 0.97:
            dpr = escolher_dentista(b.uf, "Prótese")[0]
            dente = int(rng.choice(DENTES))
            item(guia, mes, b, dpr, "Coroa provisória", dente)
            if rng.random() < 0.6:
                item(guia, mes, b, dpr, "Coroa total metalocerâmica", dente)
        else:
            do = escolher_dentista(b.uf, "Ortodontia")[0]
            item(guia, mes, b, do, "Manutenção ortodôntica")

        # ----- padrões anômalos do dentista de referência
        if padrao == "Superutilização":
            for _ in range(rng.integers(2, 5)):
                dente = int(rng.choice(DENTES))
                item(guia, mes, b, d, "Restauração resina 2 faces", dente, 2)
                item(guia, mes, b, d, "Radiografia periapical", dente)
            item(guia, mes, b, d, "Raspagem supragengival")
        elif padrao == "Upcoding (restaurações)":
            pass  # tratado na pós-edição abaixo
        elif padrao == "Repetição no mesmo dente":
            dente = int(rng.choice(DENTES))
            item(guia, mes, b, d, "Restauração resina 2 faces", dente, 2)
            if rng.random() < 0.6:  # volta em 1 a 3 meses e refaz a mesma restauração
                retornos.setdefault(mi + int(rng.integers(1, 4)), []).append((b, d, dente))
        elif padrao == "Conluio com corretor":
            for _ in range(rng.integers(2, 4)):
                dente = int(rng.choice(POSTERIORES))
                item(guia, mes, b, d, "Restauração resina 3 faces", dente, 3)
            if rng.random() < 0.35:
                item(guia, mes, b, d, "Coroa provisória", int(rng.choice(POSTERIORES)))

proc = pd.DataFrame(linhas, columns=["id_guia", "competencia", "id_beneficiario", "id_dentista",
                                     "procedimento", "dente", "faces"])

# Upcoding de restaurações: troca 1-2 faces por 3 faces na maior parte dos casos
up = proc.id_dentista.map(DPAD.padrao_injetado).eq("Upcoding (restaurações)") & proc.procedimento.str.startswith("Restauração")
troca = up & (rng.random(len(proc)) < 0.7)
proc.loc[troca, "procedimento"] = "Restauração resina 3 faces"
proc.loc[troca, "faces"] = 3

proc = proc.merge(PROC[["procedimento", "cd_proc", "grupo", "valor_tabela"]], on="procedimento")
proc["qtd"] = 1
proc["valor_informado"] = (proc.valor_tabela * rng.normal(1, 0.03, len(proc))).round(2)

# Glosa: auditoria atual (simulada) glosa ~3% por documentação + mais em itens anômalos
pad = proc.id_dentista.map(DPAD.padrao_injetado).ne("")
p_glosa = np.where(pad, 0.09, 0.03)
proc["glosado"] = rng.random(len(proc)) < p_glosa
proc["valor_pago"] = np.where(proc.glosado, 0.0, proc.valor_informado)

proc = proc.merge(benef[["id_beneficiario", "id_contrato", "segmento", "id_corretor"]], on="id_beneficiario")
proc = proc.merge(dent[["id_dentista", "especialidade", "uf"]], on="id_dentista")
proc = proc.sort_values(["competencia", "id_guia"]).reset_index(drop=True)

# Receita: vidas ativas x mensalidade por mês
rec = []
for mi, mes in enumerate(MESES):
    at = benef[benef.inicio_rel <= mi].merge(contratos[["id_contrato", "mensalidade"]], on="id_contrato")
    for seg, g in at.groupby("segmento"):
        rec.append((str(mes), seg, len(g), g.mensalidade.sum()))
receita = pd.DataFrame(rec, columns=["competencia", "segmento", "vidas", "receita"])

proc.to_parquet(OUT / "procedimentos.parquet", index=False)
benef.drop(columns=["propensao"]).to_parquet(OUT / "beneficiarios.parquet", index=False)
dent.drop(columns=["atratividade"]).to_parquet(OUT / "dentistas.parquet", index=False)
corretores.to_parquet(OUT / "corretores.parquet", index=False)
contratos.to_parquet(OUT / "contratos.parquet", index=False)
receita.to_parquet(OUT / "receita.parquet", index=False)
PROC.to_parquet(OUT / "tabela_procedimentos.parquet", index=False)

print(f"procedimentos: {len(proc):,} | guias: {proc.id_guia.nunique():,} | beneficiários: {len(benef):,} "
      f"| dentistas: {len(dent)} | anômalos: {(dent.padrao_injetado != '').sum()}")
