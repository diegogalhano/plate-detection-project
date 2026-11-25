# Código do GP_LPR (não incluído)

A arquitetura do GP_LPR usada na comparação vem do repositório público
https://github.com/valfride/gplpr (implementação não oficial do modelo de Liu et al., 2024).
Esse repositório não declara licença, por isso o código **não é redistribuído aqui**.

Para reproduzir a avaliação do GP_LPR:

```bash
git clone https://github.com/valfride/gplpr /tmp/gplpr
git -C /tmp/gplpr checkout d4297fdf2bb303777c2933541a7832087c748c09
mkdir -p third_party/gplpr/models
cp /tmp/gplpr/models/GP_LPR_arch.py /tmp/gplpr/models/__init__.py /tmp/gplpr/models/models.py third_party/gplpr/models/
```

O commit acima é o usado nos experimentos (baixado em 06/11/2026). Os pesos pré-treinados
na RodoSol-ALPR são distribuídos pelos autores e devem ficar em
`weights/gplpr_pretrained/Rodosol.pth` (arquivos `.pth` não são versionados).

A inferência usa apenas PyTorch, torchvision e NumPy; as dependências de treino do projeto
original não são necessárias.
