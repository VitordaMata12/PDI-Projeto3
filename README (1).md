# Projeto 3 — Tema 1: Robustez de classificadores a distorções de imagens

Avaliação da robustez do classificador **`convnextv2_tiny`** (timm, pré-treinado no
ImageNet) frente a 7 transformações de distorção do **AlbumentationsX**, aplicadas em
graus crescentes, sobre imagens de três classes do ImageNet: `zebra`, `Granny Smith` e
`Lakeland terrier`.

## Estrutura

```
projeto3_tema1/
├── README.md
├── requirements.txt
├── imagenet_classes.txt          # 1000 classes do ImageNet, na ordem dos índices do modelo
├── data/                         # imagens de entrada (>= 10 por classe)
│   ├── zebra/
│   ├── granny_smith/
│   └── lakeland_terrier/
├── notebooks/
│   └── projeto3_tema1.ipynb      # roteiro completo do experimento (usado na apresentação)
├── results/                      # gerado pela execução
│   ├── raw_results.csv           # 1 linha por (transformação, grau, imagem)
│   ├── summary.csv               # agregado por (transformação, grau, classe)
│   ├── thresholds.csv            # limites de robustez
│   └── figures/*.png
└── src/
    ├── config.py                 # modelo, classes, transformações e faixas de distorção
    ├── dataset.py                # carregamento e validação das imagens
    ├── distortions.py            # aplicação das transformações
    ├── model.py                  # carregamento do modelo e inferência
    ├── experiment.py             # varredura grau x classe x imagem -> CSV
    ├── analysis.py               # agregação, figuras e limiares
    └── main.py                   # interface de linha de comando
```

A separação segue uma regra simples: **`config.py` diz *o que* medir, os demais módulos
dizem *como* medir**. Para mudar faixas de distorção, classes ou o modelo, basta editar
`config.py` — nenhuma outra parte do código precisa ser tocada.

## Instalação

```bash
pip install -r requirements.txt
```

## Uso

```bash
python -m src.main check                    # confere as imagens e os nomes das classes
python -m src.main examples                 # grades qualitativas das distorções
python -m src.main run                      # experimento completo -> results/
python -m src.main run --transform Downscale GaussianBlur   # subconjunto
python -m src.main analyze                  # refaz figuras/tabelas a partir do CSV
```

Ou abra `notebooks/projeto3_tema1.ipynb`, que executa os mesmos passos com as figuras
inline e o espaço para a discussão dos resultados.

## Antes de rodar: as imagens

`data/zebra/` traz apenas a imagem de exemplo do enunciado. **É preciso completar as três
pastas com ao menos 10 imagens cada** (buscadores de internet servem, conforme o
enunciado). Recomendações:

* imagens variadas em pose, fundo, iluminação e enquadramento — o objetivo é medir o
  modelo, não um único caso particular;
* que o objeto de interesse ocupe boa parte do quadro (o pré-processamento faz recorte
  central, então objetos muito periféricos podem ser cortados);
* resolução razoável (≥ 300 px no menor lado): imagens já pequenas chegam pré-degradadas
  e contaminam a medida de `Downscale` e `GaussianBlur`;
* formatos aceitos: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`;
* evite salvar em JPEG de qualidade baixa — isso adiciona uma compressão que se soma à
  do experimento de `ImageCompression`.

Depois, `python -m src.main check` confirma as contagens.

## Metodologia

**Grau de distorção fixo.** Todas as transformações do AlbumentationsX recebem faixas
(`*_range`) e sorteiam um valor dentro delas. Passando `(val, val)` com `p=1.0`, o
sorteio se torna determinístico e `val` passa a ser o grau de distorção controlado.

**Grades de parâmetros** (definidas em `config.py`): cada grade inclui o ponto sem
distorção e vai até um grau em que o modelo claramente falha, o que permite localizar o
limite de robustez em vez de apenas constatar que ele existe.

| Transformação | Parâmetro | Faixa testada | Sem distorção |
|---|---|---|---|
| `OpticalDistortion` | `distort_range` | 0 → 2.0 (11 pontos) | 0.0 |
| `GaussianBlur` | `sigma_range` | 0 → 12 (13 pontos), `blur_range=(0,0)` | 0.0 |
| `MotionBlur` | `blur_range` | 3 → 63, kernels ímpares | 3 |
| `RandomGamma` | `gamma_range` | 10 → 700 (%) | 100 |
| `RandomBrightnessContrast` | `brightness_range` | −1 → 1 (contraste fixo em 0) | 0.0 |
| `RandomBrightnessContrast` | `contrast_range` | −1 → 2 (brilho fixo em 0) | 0.0 |
| `Downscale` | `scale_range` | 1.0 → 0.03 | 1.0 |
| `ImageCompression` | `quality_range` | 100 → 1 | 100 |

**Decisões de implementação que valem ser mencionadas na apresentação:**

* `GaussianBlur` usa `blur_range=(0, 0)`, o que faz o tamanho do kernel ser deduzido de
  `sigma`. Assim `sigma` é o único grau de liberdade da transformação.
* `MotionBlur` usa `direction_range=(0.0, 0.0)` e `allow_shifted=False`, como pede o
  enunciado, **e também** `angle_range=(0.0, 0.0)`. Sem fixar o ângulo, ele seria
  sorteado a cada imagem e adicionaria uma variável não controlada à medida. O kernel
  mínimo aceito pela biblioteca é 3, então o ponto de referência dessa transformação já
  contém uma distorção mínima.
* `RandomBrightnessContrast` tem dois parâmetros; cada um é variado com o outro fixo em
  0, para separar os dois efeitos.
* `gamma_range` é dado em porcentagem (100 = gamma 1.0 = sem alteração), e distorce em
  dois sentidos: abaixo de 100 clareia, acima escurece.

**Métricas.** Para cada (transformação, grau, classe):

* `prob_mean` — probabilidade média (softmax) atribuída à classe verdadeira. Mede a
  degradação *gradual* da confiança.
* `accuracy` — fração das imagens ainda classificadas corretamente no top-1. Mede a
  mudança *efetiva* de decisão.

As duas se complementam: a probabilidade costuma cair bem antes de a predição virar, e é
essa distância que caracteriza a margem de robustez do modelo.

**Limites do modelo** (`results/thresholds.csv`): primeiro grau, a partir do ponto sem
distorção, em que a acurácia cai abaixo de 50% (`acc_threshold_*`) ou em que a
probabilidade média cai a menos da metade do valor sem distorção (`prob50_threshold_*`).
Para transformações com dois sentidos, há um limiar para cada lado (`_lower`/`_upper`).
`NaN` indica que o limiar não foi atingido dentro da faixa testada.

**Reprodutibilidade.** `model.set_seed()` fixa as sementes de `random`, `numpy` e
`torch`; com os intervalos degenerados `(val, val)` e o ângulo do `MotionBlur` fixo, a
varredura é determinística.

## Saídas

* `results/raw_results.csv` — uma linha por (transformação, grau, imagem), com
  probabilidade da classe verdadeira, classe prevista, segunda classe mais provável e
  acerto/erro. É o dado bruto para qualquer análise adicional.
* `results/summary.csv` — agregado por classe.
* `results/thresholds.csv` — tabela de limites de robustez.
* `results/figures/<transformação>.png` — probabilidade média (com faixa de ±1 desvio) e
  acurácia em função do grau, para as três classes.
* `results/figures/exemplos_<transformação>.png` — grade qualitativa da mesma imagem em
  cada grau, útil para o vídeo.

## Entregáveis do Projeto 3

- [x] Código organizado (este repositório)
- [ ] Completar `data/` com ≥ 10 imagens por classe e executar `python -m src.main run`
- [ ] Preencher as conclusões na seção 10 do notebook
- [ ] Documento sobre o uso de IA na implementação
- [ ] Vídeo de 10 min (introdução/motivação, objetivos, metodologia — teoria e código —,
      resultados, conclusões), com todos os integrantes apresentando
