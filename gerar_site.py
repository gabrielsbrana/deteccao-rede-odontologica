"""Gera site/index.html: versão estática do painel (dados embutidos, d3 via CDN), pronta para a Vercel."""
from pathlib import Path
import json

BASE = Path(__file__).parent
PAINEL, SITE = BASE / "painel", BASE / "site"
SITE.mkdir(exist_ok=True)

ids = ["kpi_mensal", "kpi_segmento", "ranking", "avaliacao", "indicadores_modelo", "pares_corretor", "dentistas"]
dados = {i: json.loads((PAINEL / f"{i}.json").read_text())["rows"] for i in ids}

pagina = (PAINEL / "index.html").read_text()
pagina = pagina.replace('<meta name="dash-one-writer">\n<meta name="dash-form" content="dashboard">\n', "")
estilo_fim = pagina.index("</style>") + len("</style>")
css_pagina, corpo = pagina[:estilo_fim], pagina[estilo_fim:]

TOKENS = """<style>
  :root {
    --color-fg: #16181d; --color-fg-muted: #5b616e; --color-bg: #ffffff; --color-panel: #f6f7f9;
    --color-border-line: #e3e6eb; --color-ok: #1f8a4c; --color-warn: #b26a00; --color-bad: #c0352b;
    --font-anthropic-sans: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    --font-anthropic-serif: "Source Serif 4", Georgia, "Times New Roman", serif;
    --cds-font-size-caption: 12.5px; --cds-font-size-body: 15px; --cds-font-size-heading: 19px; --cds-font-size-title: 30px;
    --cds-font-weight-medium: 600;
    --cds-gap-xs: 4px; --cds-gap-sm: 8px; --cds-gap-md: 14px; --cds-gap-lg: 22px; --cds-gap-xl: 36px;
    --cds-pad-sm: 8px; --cds-pad-md: 12px; --cds-pad-lg: 18px; --cds-radius: 10px;
    --cds-chart-muted: #a3aab6; --cds-chart-grid: #eceef2; --cds-chart-axis: #c9ced6; --cds-chart-reference: #7a828f;
    --cds-text-secondary: #5b616e; --cds-surface-popover: #ffffff; --cds-border: #e3e6eb;
    --cds-shadow-popover: 0 6px 24px rgba(16, 24, 40, .12);
    --serie-0: #2563eb; --serie-1: #d97706; --serie-2: #0d9488;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --color-fg: #eceef2; --color-fg-muted: #a3aab6; --color-bg: #121418; --color-panel: #1a1d23;
      --color-border-line: #2b2f37; --color-ok: #4ade80; --color-warn: #fbbf24; --color-bad: #f87171;
      --cds-chart-muted: #6b7280; --cds-chart-grid: #23272e; --cds-chart-axis: #3a3f48; --cds-chart-reference: #9aa1ad;
      --cds-text-secondary: #a3aab6; --cds-surface-popover: #1f232a; --cds-border: #2f343c;
      --cds-shadow-popover: 0 6px 24px rgba(0, 0, 0, .5);
      --serie-0: #60a5fa; --serie-1: #fbbf24; --serie-2: #2dd4bf;
    }
  }
  html, body { margin: 0; background: var(--color-bg); color: var(--color-fg); }
  #dash-root { max-width: 1120px; margin: 0 auto; padding: 32px 24px 64px; }
  @media (max-width: 600px) { #dash-root { padding: 20px 14px 48px; } }
  .od-rodape { margin-top: 40px; font-size: var(--cds-font-size-caption); color: var(--color-fg-muted); }
  .od-rodape a { color: inherit; }
</style>"""

SHIM = """<script>
  // Implementação mínima da API do painel para rodar fora do Claude.
  (function () {
    const DADOS = window.__DADOS__;
    const desenhos = new Map();
    function rodar(nome) {
      const fn = desenhos.get(nome); if (!fn) return;
      document.querySelectorAll('[data-draw="' + nome + '"]').forEach((el) => { try { fn(el); } catch (e) { console.error(nome, e); } });
    }
    window.dash = {
      colors: ['var(--serie-0)', 'var(--serie-1)', 'var(--serie-2)'],
      data: (id) => (DADOS[id] ? { status: 'ok', data: DADOS[id] } : { status: 'missing', data: [] }),
      draw: (nome, fn) => { if (fn) desenhos.set(nome, fn); else rodar(nome); },
      onData: (fn) => fn(),
      setLink: (id) => { try { history.replaceState(null, '', '#' + id); } catch (e) {} },
      _rodarTudo: () => desenhos.forEach((_, n) => rodar(n)),
    };
  })();
</script>"""

FINAL = """<script>
  dash._rodarTudo();
  let largura = document.documentElement.clientWidth;
  window.addEventListener('resize', () => {
    const w = document.documentElement.clientWidth;
    if (Math.abs(w - largura) > 8) { largura = w; dash._rodarTudo(); }
  });
  if (location.hash) { const alvo = document.getElementById(location.hash.slice(1)); if (alvo) alvo.scrollIntoView(); }
</script>"""

# cada script da página roda em escopo próprio (como no painel original)
partes = [p.split("</script>")[0] for p in corpo.split("<script>")[1:]]
scripts_pagina = "\n".join("<script>\n{\n" + p + "\n}\n</script>" for p in partes)

html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rede odontológica – indicadores e prestadores fora do padrão</title>
<meta name="description" content="Estudo com dados simulados: indicadores de sinistro e detecção de dentistas fora do padrão.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Source+Serif+4:wght@400&display=swap" rel="stylesheet">
{TOKENS}
{css_pagina}
</head>
<body>
<div id="dash-root">
{corpo.split('<script>')[0]}
<p class="od-rodape">Gabriel Sbrana. Código em <a href="https://github.com/gabrielsbrana/deteccao-rede-odontologica">github.com/gabrielsbrana/deteccao-rede-odontologica</a></p>
</div>
<script src="https://cdn.jsdelivr.net/npm/d3@7/dist/d3.min.js"></script>
<script>window.__DADOS__ = {json.dumps(dados, ensure_ascii=False)};</script>
{SHIM}
{scripts_pagina}
{FINAL}
</body>
</html>
"""
(SITE / "index.html").write_text(html)
print("site/index.html", len(html))
