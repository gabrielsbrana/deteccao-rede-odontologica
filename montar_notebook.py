import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("# Rede odontológica: indicadores e prestadores fora do padrão\n\n"
       "**Gabriel Sbrana** · estudo para a vaga de Cientista de Dados (Odontoprev)\n\n"
       "> Dados **simulados** com a estrutura das guias de tratamento odontológico (GTO) do padrão TISS. "
       "Alguns dentistas receberam padrões anômalos de propósito, para que a detecção possa ser avaliada.\n\n"
       "Roteiro: (1) base, (2) indicadores de sinistro e rede, (3) detecção de dentistas fora do padrão, "
       "(4) relação corretor → dentista, (5) avaliação e próximos passos."),
    md("## 1. Base simulada\n12 meses (dez/2025 a nov/2026), segmentos Corporativo, PME e Individual, "
       "dentistas em 8 UFs e 7 especialidades. Padrões injetados: superutilização, upcoding (restaurações e endodontia), "
       "repetição no mesmo dente e um anel de conluio entre corretores e dentistas."),
    code("%run gerar_base.py\nimport pandas as pd\nproc = pd.read_parquet('data/procedimentos.parquet')\nproc.head()"),
    md("## 2. Indicadores, 3. Detecção e 4. Corretor → dentista\nO pipeline completo está em `analise.py` "
       "(regras de negócio, z-score robusto por especialidade, Isolation Forest e score combinado com motivos)."),
    code("%run analise.py"),
    code("kpi = pd.read_csv('out/kpi_segmento.csv')\n"
         "kpi[['segmento','sinistralidade','custo_por_vida_mes','guias_por_mil_vidas','taxa_glosa','pct_preventivo']].round(3)"),
    code("import matplotlib.pyplot as plt\n"
         "m = pd.read_csv('out/kpi_mes_segmento.csv')\n"
         "ax = m.pivot(index='competencia', columns='segmento', values='sinistralidade').plot(figsize=(9,3.5), marker='o')\n"
         "ax.set_ylabel('Sinistralidade'); ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0%}'); ax.set_title('Sinistralidade mensal por segmento'); plt.tight_layout()"),
    code("rk = pd.read_csv('out/ranking_dentistas.csv')\n"
         "rk[['posicao','id_dentista','especialidade','uf','score_risco','custo_acima_pares','motivos','padrao_injetado']].head(20)"),
    code("pd.read_csv('out/pares_corretor_dentista_suspeitos.csv')"),
    md("## 5. Avaliação"),
    code("import json\npd.Series(json.load(open('out/resumo.json'))['avaliacao'])"),
    md("### Leitura\n"
       "- O score combinado acerta bem mais que ordenar pelo custo total, que só encontra quem atende muita gente.\n"
       "- Cada alerta vem com o motivo (quais indicadores fogem dos pares), o que a auditoria precisa para agir e justificar glosas.\n"
       "- A análise corretor → dentista encontra o anel sem nenhum rótulo, só pela concentração anormal de adesões novas.\n\n"
       "### Próximos passos com dados reais\n"
       "1. Trocar a base simulada pelas guias reais e usar o histórico da auditoria como rótulo (modelo supervisionado + calibração do limiar pelo custo de auditar).\n"
       "2. Grafo beneficiário–dentista–corretor com detecção de comunidades.\n"
       "3. Monitorar o score mês a mês e medir o valor recuperado por alerta auditado."),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbf.write(nb, "deteccao_rede_odontologica.ipynb")
print("ok")
