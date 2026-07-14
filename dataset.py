{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Projeto 3 — Tema 1: Robustez de classificadores a distorções de imagens",
    "",
    "Este notebook conduz o experimento de ponta a ponta. A lógica está nos módulos de",
    "`src/`, de modo que aqui ficam apenas a orquestração, as figuras e a discussão.",
    "",
    "**O que é feito**",
    "",
    "1. Coleta de ao menos 10 imagens de cada uma das classes do ImageNet `zebra`,",
    "   `Granny Smith` e `Lakeland terrier` (pastas em `data/`).",
    "2. Aplicação de 7 transformações do AlbumentationsX em vários graus de distorção.",
    "3. Classificação de cada imagem distorcida com o modelo `convnextv2_tiny` (timm).",
    "4. Análise da probabilidade da classe verdadeira e da acurácia em função do grau",
    "   de distorção, e localização do ponto em que o modelo passa a errar.",
    "",
    "| Transformação | Parâmetro variado | Sem distorção |",
    "|---|---|---|",
    "| `OpticalDistortion` | `distort_range` | 0.0 |",
    "| `GaussianBlur` | `sigma_range` | 0.0 |",
    "| `MotionBlur` | `blur_range` (com `direction_range=(0,0)`, `allow_shifted=False`) | 3 (kernel mínimo) |",
    "| `RandomGamma` | `gamma_range` | 100 |",
    "| `RandomBrightnessContrast` | `brightness_range` e `contrast_range` (variados separadamente) | 0.0 |",
    "| `Downscale` | `scale_range` | 1.0 |",
    "| `ImageCompression` | `quality_range` | 100 |"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Preparação do ambiente"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# No Google Colab, descomente a linha abaixo:",
    "# !pip install -q albumentationsx timm",
    "",
    "import sys",
    "from pathlib import Path",
    "",
    "# Permite importar o pacote `src` a partir da raiz do projeto.",
    "ROOT = Path.cwd().parent if Path.cwd().name == \"notebooks\" else Path.cwd()",
    "sys.path.insert(0, str(ROOT))",
    "",
    "import matplotlib.pyplot as plt",
    "import pandas as pd",
    "",
    "from src import analysis, config, dataset, distortions, experiment",
    "from src import model as model_mod",
    "",
    "pd.set_option(\"display.width\", 160)",
    "print(\"Raiz do projeto:\", ROOT)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Conferência do conjunto de imagens",
    "",
    "As imagens ficam em `data/<pasta>/`. O enunciado exige no mínimo 10 imagens por",
    "classe; a célula abaixo confere isso e também confere se os nomes das classes",
    "batem exatamente com `imagenet_classes.txt` (a grafia importa: é",
    "`Lakeland terrier`, com `t` minúsculo)."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "classes = dataset.load_imagenet_classes()",
    "dataset.check_classes_exist(classes)",
    "",
    "counts = dataset.check_dataset()",
    "samples = dataset.load_samples()",
    "print(f\"\\nTotal de imagens carregadas: {len(samples)}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Como uma distorção é aplicada",
    "",
    "A função `apply_transform` recebe a imagem e um dicionário com a classe da",
    "transformação e seus parâmetros. O ponto essencial é usar `p=1.0` (a",
    "transformação sempre é aplicada) e um intervalo com mínimo igual ao máximo,",
    "`(val, val)`: o AlbumentationsX sorteia o parâmetro dentro da faixa, e igualar os",
    "extremos torna o grau de distorção determinístico."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import albumentations as alb",
    "import numpy as np",
    "",
    "img = samples[0].image",
    "val = 0.1",
    "",
    "transform_dict = {",
    "    \"class\": alb.Downscale,",
    "    \"parameters\": {\"scale_range\": (val, val)},",
    "}",
    "img_t = distortions.apply_transform(img, transform_dict)",
    "",
    "fig, axs = plt.subplots(1, 2, figsize=(10, 5))",
    "axs[0].imshow(img); axs[0].set_title(\"original\"); axs[0].axis(\"off\")",
    "axs[1].imshow(img_t); axs[1].set_title(f\"Downscale scale_range=({val}, {val})\"); axs[1].axis(\"off\")",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Carregamento do modelo e predição de referência",
    "",
    "O `timm` também fornece o pré-processamento correto do modelo (redimensionamento,",
    "recorte e normalização usados no treinamento). Usar o pré-processamento errado",
    "alteraria os resultados independentemente da distorção."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "model_mod.set_seed()",
    "model, transforms, device = model_mod.load_model(config.MODEL_NAME)",
    "print(\"Modelo:\", config.MODEL_NAME, \"| dispositivo:\", device)",
    "",
    "sample = samples[0]",
    "probs = model_mod.apply_model(sample.image, model, transforms, device)",
    "model_mod.build_results(probs, classes, sample.true_class)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Inspeção qualitativa dos graus de distorção",
    "",
    "Antes de medir, vale olhar: as grades abaixo mostram a mesma imagem em cada grau",
    "da grade definida em `src/config.py`. Elas ajudam a checar se as faixas escolhidas",
    "cobrem desde \"imperceptível\" até \"claramente destruído\"."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "for spec in config.DISTORTIONS:",
    "    analysis.plot_examples(sample.image, spec, show=True)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Experimento completo",
    "",
    "Para cada transformação, cada grau de distorção e cada imagem, registra-se a",
    "probabilidade atribuída à classe verdadeira, a classe prevista (top-1) e a",
    "segunda classe mais provável. São ~95 graus de distorção x N imagens inferências;",
    "em CPU isso leva alguns minutos."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "df = experiment.run_experiment(samples=samples)",
    "df.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Agregação",
    "",
    "Para cada (transformação, grau, classe) calcula-se:",
    "",
    "* **probabilidade média** da classe verdadeira (com desvio-padrão entre as imagens);",
    "* **acurácia**: fração das imagens da classe ainda classificadas corretamente.",
    "",
    "A probabilidade mostra a degradação gradual da confiança; a acurácia mostra o",
    "momento em que a decisão de fato muda."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "summary = analysis.summarize(df)",
    "summary.head(10)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 8. Curvas de probabilidade e acurácia em função do grau de distorção"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "for spec in config.DISTORTIONS:",
    "    analysis.plot_transform(spec, summary, show=True)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 9. Limites do modelo",
    "",
    "A tabela abaixo localiza, para cada transformação e classe, o primeiro grau em que:",
    "",
    "* a **acurácia** cai abaixo de 50% (`acc_threshold_*`);",
    "* a **probabilidade média** cai a menos da metade do valor sem distorção (`prob50_threshold_*`).",
    "",
    "A busca parte sempre do ponto sem distorção. Transformações com dois sentidos",
    "(gamma abaixo/acima de 100, brilho e contraste negativos/positivos) têm um limiar",
    "para cada lado (`_lower` e `_upper`). `NaN` significa que o limiar não foi",
    "atingido dentro da faixa testada — ou seja, o modelo se manteve robusto."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "thresholds = analysis.compute_thresholds(summary)",
    "thresholds"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Em que a rede erra quando erra?",
    "",
    "Ver *para qual* classe a predição migra costuma ser mais informativo do que só",
    "saber que ela errou (por exemplo, `Granny Smith` muito borrada tende a virar",
    "outra fruta ou objeto verde e arredondado)."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "erros = df[df[\"correct\"] == 0]",
    "(erros.groupby([\"folder\", \"predicted_class\"])",
    "      .size()",
    "      .sort_values(ascending=False)",
    "      .groupby(level=0, group_keys=False)",
    "      .head(5))"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 10. Conclusões",
    "",
    "*Preencher com base nas figuras e na tabela de limiares acima.* Pontos a cobrir:",
    "",
    "* Quais distorções o `convnextv2_tiny` tolera bem e quais o derrubam rapidamente?",
    "* Os limites são iguais para as três classes? Alguma classe é mais frágil, e por quê",
    "  (textura x cor x forma)?",
    "* A probabilidade cai antes da acurácia? Isto é, o modelo \"hesita\" antes de errar?",
    "* Distorções em dois sentidos são simétricas (ex.: escurecer x clarear)?",
    "* Que relação isso tem com as distorções vistas durante o treinamento (aumento de",
    "  dados) e com situações reais de uso (fotos ruins, compressão, câmera em movimento)?"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.12"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}