### Relatório Projeto: Modelos Generativos para Imagens

**Estudantes:** Guilherme Oliveira Mussa Tavares

**Data:** 06/12/2026

**Link do Vídeo Explicativo:** https://youtu.be/DQmhVxEG-xM

**Link do Código:**

- GitHub: https://github.com/guilhermeomt/espcd-ufmg-imagegen-projeto-pratico
- Colab: https://colab.research.google.com/drive/1rvxM92uWKrfeJFC9WxDAHP0oS6cMrb_p?usp=sharing

#### 1 Artigo e Código Público Escolhido

**Informações sobre o artigo escolhido**

- Título: Image-to-Image Translation with Conditional Adversarial Networks
- Autores: Phillip Isola, Jun-Yan Zhu, Tinghui Zhou, Alexei A. Efros
- Ano/Conferência: 2017 / CVPR
- Link (arXiv/DOI): [https://arxiv.org/abs/1611.07004](https://arxiv.org/abs/1611.07004)
- URL do GitHub original: [https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) (Implementação oficial em PyTorch, sucessora do código original em Lua/Torch)

**Tipo de modelo proposto**

[ ] VAE

[x] GAN

[ ] Difusão

[ ] Outro: [Nome]

**Descreva com suas palavras o objetivo do artigo escolhido (em 2 linhas):**

O artigo propõe um modelo genérico de tradução imagem-para-imagem baseado em redes adversariais generativas condicionais (cGANs), aplicável a tarefas como colorização de imagens em preto e branco no espaço CIE $L^*a^*b^*$. No experimento original de colorização, os autores treinaram o modelo sobre o ImageNet (~1,2 milhão de imagens); neste trabalho, reproduziu-se o experimento no subconjunto **Imagenette** (9.296 imagens RGB de treino e 3.856 de teste, após remoção de imagens originalmente em escala de cinza).

#### 2 Execução da Base Pública

##### Ambiente de Execução:

- **Plataforma:**
  - [x] Google Colab
  - [ ] Máquina Local
  - [ ] Outro: [Descrição]
- **Acelerador / VRAM:**
  - GPU NVIDIA T4 (15 GB)
- **Framework e bibliotecas importantes:**
  - Python 3.13
  - PyTorch (CUDA)
  - `segmentation-models-pytorch`, `scikit-image`, `lpips`

##### Uso do código original

**Código executou sem problemas?**

[x] Sim, sem problemas.

[ ] Não, precisou de ajustes de dependências/caminhos (descreva em 1 linha o que corrigiu): [...]

[ ] Não executou por erro crítico (detalhe na Seção 5).

**Uso de pesos:**

[ ] Checkpoint pré-treinado oficial

[x] Treinado do zero (8 de batch size, 50 épocas com taxa fixa + 50 com decaimento linear)

#### 3 Modificação Implementada na Base Pública

##### Hipótese da Modificação

**O que foi alterado:**

Substituição do gerador original (U-Net 256 treinado do zero) por uma arquitetura U-Net com um **encoder ResNet-34 pré-treinado no ImageNet** (por meio da biblioteca `segmentation-models-pytorch`), mantendo inalterados a função de perda, o discriminador PatchGAN 70x70, o otimizador Adam e o cronograma de 100 épocas.

**Motivação teórica:**

Como o Imagenette possui apenas 9.296 imagens de treino (<0,8% do ImageNet original), uma U-Net inicializada aleatoriamente precisa aprender simultaneamente representações semânticas das classes e o mapeamento de cor $L \rightarrow ab$, resultando em convergência lenta ($\mathcal{L}_{L1}$ de 10,1 a 6,9 em 100 épocas) e tendência a cores mais dessaturadas ou inconsistências locais.

O uso de transfer learning fornece representações semânticas ricas desde o início do treinamento, utilizando taxa de aprendizado (multipicador 0,1x no encoder e 1x no decoder) para adaptar o encoder sem destruir os pesos pré-treinados.

**Resultado esperado:**

Convergência mais rápida do gerador e cores mais naturais e consistentes em regiões semânticas complexas.

##### Trecho de Código Modificado (Code Diff)

**Arquivo criado/adicionado:**

- `models/pretreined_colorization_model.py` (subclasse de `ColorizationModel` em `models/colorization_model.py`)

```python
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from .colorization_model import ColorizationModel
from . import networks


class PretreinedResnetUnet(nn.Module):
    def __init__(self, output_nc=2, encoder_weights="imagenet"):
        super().__init__()
        self.unet = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=output_nc,
            activation=None,
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x + 1.0) * 0.5  # [-1, 1] -> [0, 1]
        x = x.repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std
        return torch.tanh(self.unet(x))


class PretreinedColorizationModel(ColorizationModel):
    def __init__(self, opt):
        super().__init__(opt)
        encoder_weights = "imagenet" if (self.isTrain and not opt.continue_train) else None
        self.netG = PretreinedResnetUnet(output_nc=opt.output_nc, encoder_weights=encoder_weights)

        if self.isTrain:
            enc_params = list(self.netG.unet.encoder.parameters())
            enc_ids = {id(p) for p in enc_params}
            dec_params = [p for p in self.netG.parameters() if id(p) not in enc_ids]
            self.optimizer_G = torch.optim.Adam(
                [
                    {"params": dec_params, "lr": opt.lr},
                    {"params": enc_params, "lr": opt.lr * 0.1},
                ],
                lr=opt.lr,
                betas=(opt.beta1, 0.999),
            )
            self.optimizers[0] = self.optimizer_G

    def setup(self, opt):
        # Move netG sem chamar init_weights() para preservar os pesos pré-treinados
        self.netG.to(self.device)
        if self.isTrain:
            self.netD = networks.init_net(self.netD, opt.init_type, opt.init_gain).to(self.device)
        if not self.isTrain or opt.continue_train:
            load_suffix = f"iter_{opt.load_iter}" if opt.load_iter > 0 else opt.epoch
            self.load_networks(load_suffix)
        self.print_networks(opt.verbose)
        if self.isTrain:
            self.schedulers = [networks.get_scheduler(optimizer, opt) for optimizer in self.optimizers]
```

**Explicação da mudança no código (1 linha):**

O gerador U-Net 256 original (usado no artigo) foi substituído por uma U-Net com encoder ResNet-34 pré-treinado no ImageNet, usando taxa de aprendizado mais lenta (0,1x) para o encoder.
`
</br >

#### 4 Resultados Obtidos (Caso de Sucesso)

**Comparativo Visual**

| Base Original                                          | Com a Sua Modificação                                   |
| ------------------------------------------------------ | ------------------------------------------------------- |
| ![Exemplos Saída Modelo Baseline](assets/baseline.png) | ![Exemplos Saída Modelo Customizado](assets/custom.png) |

**Análise Visual (1 parágrafo):**

O modelo com encoder ResNet-34 pré-treinado apresentou melhoria consistente em fidelidade de cor e coerência semântica em comparação ao modelo baseline. Enquanto o baseline tende a produzir cores mais lavadas ou manchas pontuais em objetos complexos (como manchas rosadas na pelagem branca dos cães, tons metálicos acinzentados na trompa dourada), o modelo modificado preservou tons naturais de pele e de superfícies metálicas.

**Métricas e Desempenho**

Avaliação quantitativa sobre todas as **3.856 imagens do conjunto de teste**.

| Modelo                                  |   LPIPS    |    SSIM    | Tempo de Treino (GPU T4) |
| :-------------------------------------- | :--------: | :--------: | :----------------------: |
| **Baseline (100 épocas)**               |   0.1757   |   0.8861   |   535,7 min (8h 55min)   |
| **Pré-treinado ResNet-34 (100 épocas)** | **0.1544** | **0.8972** |   538,0 min (8h 58min)   |
| **Pré-treinado ResNet-34 (50 épocas)**  |   0.1557   |   0.8955   |          ~4,5 h          |

**A hipótese se confirmou?**

[x] Sim

[ ] Parcialmente

[ ] Não

**Justificativa curta:** O gerador com encoder ResNet-34 pré-treinado convergiu mais rapidamente na perda de reconstrução $\mathcal{L}_{L1}$ e superou o modelo baseline em todas as métricas avaliadas sobre as imagens de teste.

#### 5. Diagnóstico de Falhas e Post-Mortem (Caso NÃO Tenha Gerado Resultados)

Não aplicável.

#### 6 Conclusão Rápida

**Principal aprendizado prático:**

Em cenários de poucos dados, introduzir transfer learning no encoder do gerador foi uma intervenção simples que trouxe ganhos claros de convergência, qualidade visual e métricas perceptuais (**LPIPS** e **SSIM**). O experimento também evidenciou um cuidado prático essencial em GAN: a importância de monitorar o equilíbrio entre gerador e discriminador, já que o checkpoint da época 50 praticamente empatou em métricas com a época 100, pela metade do tempo de treinamento.
