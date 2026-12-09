# Reconhecimento de placas veiculares brasileiras (Mercosul e padrão antigo)

Código e texto do Trabalho de Conclusão de Curso de Diego Monteiro Galhano dos Santos (Engenharia de Telecomunicações, UFF), orientado pela Prof.ª Dr.ª Dianne Scherly Varela de Medeiros.

Título: *Sistema de reconhecimento automático de placas veiculares no padrão Mercosul baseado em visão computacional e aprendizado de máquina*.

## Escopo

O sistema **reconhece o texto da placa a partir do recorte da placa**. Ele não detecta a placa em uma foto completa do veículo, porque nenhum dos conjuntos de dados disponíveis tem cenas completas. A detecção fica como limitação e trabalho futuro.

- Layouts: Mercosul (`^[A-Z]{3}[0-9][A-Z][0-9]{2}$`) e antigo cinza (`^[A-Z]{3}[0-9]{4}$`).
- Modelo principal: CRNN própria (CNN + BiLSTM + CTC), treinada do zero no UFPR-SR-Plates (`weights/ufpr_sr_crnn_v2.pt`).
- Comparação com GP_LPR (pré-treinado no RodoSol-ALPR, sem *fine-tuning*), EasyOCR e Tesseract, com as mesmas imagens e métricas.
- Métricas: acurácia exata, acurácia posicional por caractere, CER, formato válido e tempo por imagem, por layout e por resolução (LR/HR), por imagem e por *track* (voto por posição entre 5 quadros).

Resultados no teste (4.005 *tracks*, 20.025 imagens por resolução; avaliação única com configuração congelada):

| Reconhecedor | Exato HR | Exato LR | Fusão HR | Fusão LR | ms/imagem |
|---|---|---|---|---|---|
| CRNN v2 | 63,6% | 27,1% | 69,2% | 38,3% | 1,23 (GPU) |
| GP_LPR | 50,3% | 0,9% | 61,4% | 1,3% | 3,64 (GPU) |
| EasyOCR | 7,3% | 0,0% | 11,9% | 0,0% | 5,93 (GPU) |
| Tesseract | 3,7% | 0,0% | 7,5% | 0,0% | 80,81 (CPU) |

O protocolo experimental e a discussão dos resultados estão no texto do TCC (`docs/latex/`, arquivo principal `main_versao_alternativa.tex`).

## Estrutura

```
scripts/
  reconhecer.py             # uso do sistema: imagem, pasta ou track → CSV de leituras
  train_mercosul_ocr.py     # treino/avaliação da CRNN (modelo, pré-processamento, leitura do split)
  evaluate_recognizers.py   # avaliação unificada dos 4 reconhecedores (padrão: validação)
  plate_metrics.py          # métricas, fusão por track e correção heurística
  make_report.py            # tabelas LaTeX e figuras do Cap. 4 a partir dos CSVs
  compare_gplpr_tesseract.py, ocr_baseline.py
                            # exploratórios, mas ainda usados pelo motor GP_LPR de evaluate_recognizers.py
tests/test_plate_metrics.py # testes das métricas, da CRNN e de reconhecer.py (sem o dataset)
third_party/gplpr/          # instruções para obter a arquitetura do GP_LPR (código não incluído; ver abaixo)
docs/latex/                 # texto do TCC (modelo PET-Tele), tabelas e figuras geradas
outputs/eval/               # resumos das métricas (validation_*, testing_*), McNemar, sementes, rejeição
outputs/logs/               # logs de treino e avaliação
data/, weights/             # não versionados (dataset e pesos)
```

## Ambiente

Testado com Python 3.14, PyTorch 2.14.1+cu130 e GPU NVIDIA RTX 3060 (Linux). O Tesseract 5 precisa estar instalado no sistema (`tesseract-ocr`).

```bash
python -m venv .venv
.venv/bin/pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install -r requirements.txt
```

Arquivos não versionados que precisam ser obtidos à parte:
- `data/UFPR-SR-plates/`: dataset UFPR-SR-Plates, mediante solicitação aos autores (ver Licença).
- `weights/ufpr_sr_crnn_v2.pt`: CRNN treinada (gerada pelo treino abaixo).
- `weights/gplpr_pretrained/Rodosol.pth`: pesos pré-treinados do GP_LPR (repositório dos autores).
- `third_party/gplpr/models/`: código da arquitetura do GP_LPR (ver [`third_party/gplpr/README.md`](third_party/gplpr/README.md)).

## Uso

Todos os comandos partem da raiz do projeto.

**Reconhecer placas** (CRNN v2; GPU se disponível):

```bash
.venv/bin/python scripts/reconhecer.py placa.png                       # uma imagem
.venv/bin/python scripts/reconhecer.py pasta/ --saida outputs/leituras.csv
.venv/bin/python scripts/reconhecer.py track_01/ track_02/ --track      # funde os quadros de cada pasta
```

Saída: CSV com `arquivo, leitura, layout_detectado (mercosul/antiga/invalido), formato_valido, confianca, tempo_ms` e, com `--track`, um segundo CSV (`*_tracks.csv`) com a leitura fundida por voto por posição. `--corrigir` acrescenta a coluna `leitura_corrigida` (heurística letra↔dígito, separada da leitura bruta). A entrada deve ser o **recorte da placa**.

**Treinar a CRNN** (~11 min na RTX 3060):

```bash
.venv/bin/python -u scripts/train_mercosul_ocr.py --layouts both --device cuda \
  --epochs 60 --patience 8 --select-by accuracy --seed 42 \
  --checkpoint weights/ufpr_sr_crnn_v2.pt
```

O checkpoint é selecionado pela acurácia exata média de **validação** (HR+LR).

Hiperparâmetros usados no modelo do TCC (os mesmos da Tabela 3.2 do texto):

| Hiperparâmetro | Valor | Origem |
|---|---|---|
| Entrada | 32×128 pixels, tons de cinza, proporção preservada, preenchimento branco | altura da CRNN original (Shi et al.); largura pela proporção dos recortes |
| Blocos convolucionais | 5 (32, 64, 128, 256, 256 filtros); 3×3 nos quatro primeiros, 2×1 no último | CRNN original, reduzida |
| Camadas recorrentes | 2 LSTM bidirecionais, 128 unidades por direção | CRNN original (256), reduzida |
| Dropout entre as LSTM | 0,15 | manual |
| Otimizador | AdamW | escolha usual |
| Taxa de aprendizado inicial | 1e-3 | padrão do PyTorch |
| Decaimento de pesos | 1e-4 | manual |
| Tamanho do lote | 128 | manual |
| Limite da norma do gradiente | 5 | manual |
| Redução da taxa (ReduceLROnPlateau) | fator 0,5 após 2 épocas sem melhora; mínimo 1e-5 | manual |
| Parada antecipada | 8 épocas sem melhora; máximo de 60 épocas | manual |
| Aumento de dados | contraste ±15%, brilho ±8%, ruído gaussiano σ = 0,025 com probabilidade 0,35 | manual |
| Critério de seleção | média da acurácia exata LR e HR na validação | manual |
| Sementes | 42 (modelo principal); 7 e 123 (variabilidade) | manual |

Nenhum desses valores foi obtido por busca sistemática de hiperparâmetros.

**Análises complementares pedidas pela banca** (IC 95%, precisão/revocação/F1, matriz de confusão, concordância entre quadros, tempo de treino), a partir das leituras por imagem do teste (`outputs/eval/testing_*_images.csv`, não publicadas; regeneradas por `scripts/evaluate_recognizers.py`), sem retreinar os modelos:

```bash
.venv/bin/python scripts/analises_banca.py --latex   # CSVs em outputs/eval/banca_*.csv; tabelas e figuras em docs/latex/
```

**Avaliar os reconhecedores** (padrão: validação; o teste só com a configuração congelada):

```bash
.venv/bin/python scripts/evaluate_recognizers.py --engines crnn gplpr tesseract easyocr
.venv/bin/python scripts/make_report.py --split testing   # tabelas e figuras em docs/latex/
```

**Testes:**

```bash
.venv/bin/python -m unittest tests.test_plate_metrics -v
```

**Compilar o texto:**

```bash
cd docs/latex && latexmk -pdf -outdir=../../build/latex main_versao_alternativa.tex
```

## Licença do dataset e dados sensíveis

O UFPR-SR-Plates é distribuído pelos autores apenas para pesquisa, mediante solicitação, e **não pode ser redistribuído**. Nenhuma imagem do dataset é versionada neste repositório (o `.gitignore` bloqueia imagens fora de `docs/latex/figures/`). Também não são versionados os CSVs com as leituras por imagem (`outputs/eval/*_images.csv` e similares), porque contêm os textos das placas do dataset; eles são regenerados por `scripts/evaluate_recognizers.py` a partir do dataset. Os arquivos publicados em `outputs/` trazem apenas métricas agregadas e logs.

Citação: R. Nascimento et al., *Journal of the Brazilian Computer Society*, 31(1):435–448, 2025. DOI: [10.5753/jbcs.2025.5159](https://doi.org/10.5753/jbcs.2025.5159).

As imagens exploratórias do diretório `archive/` (não versionado) vêm do Kaggle `luisasr2/brazilian-license-plate-ocr` (Apache 2.0).
