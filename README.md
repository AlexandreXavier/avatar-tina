# Tina — ateliê 3D

App web com um modelo 3D criado a partir de duas fotografias e tecidos simulados que caem sobre o corpo real do modelo.

## Correr

```bash
npm install
```

```bash
npm run dev
```

Abre http://localhost:4200. Precisa de um browser com WebGL: em Macs antigos o Chrome e o Safari podem não o ter, e aí usa-se o Firefox.

A porta não pode ser a 4190: o Firefox e o Safari bloqueiam-na.

## O que não está neste repositório

O modelo 3D (`public/models/`) e as fotografias (`public/refs/`, `refs/`) são de uma pessoa real e ficam fora do repositório. Sem esses ficheiros a app não arranca: servem a versão publicada, mas não vêm com o código.

## Publicar

```bash
vercel deploy --prod
```

Corre-se a partir da pasta que tem o modelo e as fotografias. O `.vercelignore` substitui o `.gitignore`, para que sigam para o site. Por isso o projeto do Vercel não deve ser ligado ao GitHub: uma publicação feita a partir do repositório sairia sem modelo.

## O que faz

- **Modelo**: corpo inteiro, rodável, com vistas Corpo, Busto, Rosto, Perfil e Costas (teclas 1 a 5).
- **Comparar com a fotografia**: põe a câmara no sítio exato de onde a foto foi tirada e deixa deslizar entre foto e modelo.
- **Peças**: xaile, poncho, manto, capa, cachecol e avental, em 5 tecidos, 3 padrões e 6 cores. "Surpreende-me" combina ao acaso. Há vento, câmara lenta e rotação automática.
- **Poses**: De pé, Descontraída, Mãos na cintura, Braços abertos, A andar, Acenar e Sentada (com banco). O tecido acompanha o movimento e os fechos seguem o corpo. A comparação com a fotografia usa sempre a pose original.
- **Desapertar** (D): toca num fecho para o abrir; arrasta o tecido para o puxar. "Desapertar tudo" abre todos.
- **Cortar** (C): traça uma linha sobre o tecido; o corte abre ao largar. Fora do tecido, arrastar roda a câmara.
- **Prender** (P): toca no tecido para pôr um alfinete, ou puxa-o e larga-o onde deve ficar preso. Tocar no alfinete tira-o.
- **Desfazer** (Z, até 12 passos) e **Repor** (R).
- **Luz**: Retrato, Janela e Palco. **Guardar imagem** exporta um PNG e **Gravar vídeo** uma volta de 6 segundos.

As ferramentas atuam nas peças colocadas por cima. A camisa, a t-shirt e as calças da fotografia fazem parte do modelo.

## Como o modelo foi feito

1. `refs/ficha.webp` foi separada em frente, costas e rosto; o corpo e a cabeça foram reconstruídos em 3D no Higgsfield (Hunyuan3D 3.1).
2. `pipeline/align.py` deteta 468 pontos do rosto e calcula a câmara do retrato.
3. `pipeline/merge.py` une cabeça e corpo, corrige o rosto para coincidir com a foto e projeta a foto na textura.
4. `pipeline/retouch.py head|body` retoca cabelo, gola, decote e pescoço (o rosto fica bloqueado) e desenha madeixas no topo da cabeça.
5. `pipeline/pack.py` reduz a malha, grava `public/models/avatar.glb` e o campo de distâncias usado nas colisões.
6. Cabelo: `strands.py` pinta as madeixas dos lados, que nenhuma foto mostra; o que o retrato mostra de frente e o rosto ficam como estão. Também corrige as zonas que a digitalização trocou (pele ou camisa tomadas por cabelo e o contrário), limpa o relevo nesses sítios (`gen/*_normal_hair.png`) e, no fim, repõe o rosto ponto por ponto.
7. Poses: `armcut.py` e `rig.py` soltam os braços do tronco e ligam a malha a 16 ossos, `heal.py` limpa as zonas onde estavam colados, retira fragmentos soltos à volta do pescoço e fecha a fenda do decote, `poses.py` define as poses e `bake.py parts` / `bake.py <pose>` gravam o que o tecido sente. A ordem é: `strands.py`, `armcut.py imagem.png`, `rig.py`, `heal.py`, `pack.py write`, `poses.py`, `bake.py`.

A altura (1,65 m) é uma suposição: muda `HEIGHT` em `pipeline/pack.py`.

## Código

Escrito de raiz. A ideia veio do ClothLab 3D, cuja licença não permite copiar o código, por isso nada dele foi reutilizado. Usa three.js (MIT).

`src/cloth.js` simula o tecido, `src/cut.js` corta-o, `src/body.js` move o esqueleto e a superfície de colisão, `src/tools.js` trata do rato e do toque, `src/pieces.js` define as peças e os fechos. Testes, a partir de `pipeline/`: `node cuttest.mjs manto`, `node posetest.mjs capa sentada`, `node surfacetest.mjs`, `node poketest.mjs capa`, `node fabrictest.mjs xaile`.
