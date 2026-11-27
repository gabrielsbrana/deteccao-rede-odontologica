# Detecção de prestadores fora do padrão em rede odontológica

Estudo de portfólio com **dados simulados** no formato das guias odontológicas (GTO) do padrão TISS.

- `gerar_base.py` gera 12 meses de guias, beneficiários, dentistas, corretores e contratos, com padrões anômalos injetados.
- `analise.py` calcula indicadores (sinistralidade, glosa, % preventivo, utilização), faz a detecção por dentista (regras + z-score robusto por especialidade + Isolation Forest) e a análise corretor → dentista.
- `deteccao_rede_odontologica.ipynb` roda tudo, do início ao fim.

Resultado na simulação: 85% de precisão nos 26 primeiros da fila (contra 35% ordenando só pelo custo total), 100% dos casos entre os 50 primeiros e o anel de conluio encontrado sem nenhum rótulo.

```bash
pip install pandas numpy scikit-learn pyarrow matplotlib
python gerar_base.py && python analise.py
```

## Painel

`site/index.html` é o painel em versão estática (dados simulados embutidos, d3 via CDN), gerado por `python gerar_site.py` e publicado na Vercel com `vercel.json` (pasta de saída `site`).
