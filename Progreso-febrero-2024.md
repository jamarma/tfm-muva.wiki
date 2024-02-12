![](https://github.com/jamarma/tfm-muva/blob/main/wiki/febrero2024/banner.png)

## Prueba de métodos de detección de carril del estado del arte

Para empezar a familiarizarme con CUDA, Pytorch y la detección de carril empezaré por intentar hacer funcionar los códigos propuestos por los autores del [estado del arte](https://github.com/jamarma/tfm-muva/wiki/Trabajos-relacionados#detecci%C3%B3n-de-carril).

Cada proyecto depende de una versión de CUDA y Pytorch distintas. Manejar diferentes versiones de Pytorch es factible con entornos virtuales de Python, pero manejar varias versiones de CUDA puede provocar conflictos y no siempre son sencillas de instalar.

Tras estar pegándome con ello varios días, he conseguido solucionarlo y he escrito una [Guía para manejar múltiples versiones de CUDA](https://github.com/jamarma/tfm-muva/wiki/Manejar-m%C3%BAltiples-versiones-de-CUDA) con todos los pasos necesarios para hacerlo funcionar correctamente.

Estuve mirando métodos como UFLD, CLRNet o LaneATT, pero la mayoría no tenía un código claro para realizar inferencia. Normalmente están enfocados en ser evaluados en datasets como [CULane](https://xingangpan.github.io/projects/CULane.html) o [TuSimple](https://github.com/TuSimple/tusimple-benchmark). Buscando encontré [LaneDet](https://github.com/Turoad/lanedet) que es un toolbox basado en Pytorch que ofrece la oportunidad de realizar inferencia con algunos de los métodos del estado del arte de detección de carril. Sabiendo esto, mi próximo objetivo es entender el código que usa para inferencia y de esta manera comprender cómo se usan los modelos de detección de carril.

### LaneDet: Toolbox de inferencia para detección de carril

> [Código fuente de LaneDet](https://github.com/Turoad/lanedet)

El primer paso es hacer funcionar el código en mi ordenador. El proyecto tiene como requisitos: python3.8, torch==1.8.0, torchvision==0.9.0 y CUDA 10.1. He intentado instalar todo eso en mi ordenador con Ubuntu 22.04 pero no ha sido posible, CUDA 10.1 sólo es compatible hasta Ubuntu 18.04.

No quería instalarme un SO que es 2 versiones más viejo y he conseguido hacer funcionar el código con: python3.10, torch==2.2.0, torchvision==0.17.0 y CUDA 12.1. Además he tenido que cambiar algunas partes del código Python para que fueran compatibles con las nuevas versiones de las librerías en Python 3.10, las apunto a continuación por si me vuelve a hacer falta.

```
In file lanedet/lanedet/datasets/process/transforms.py
import collections -> import collections.abc as collections

In file lanedet/lanedet/models/backbones/mobilenet.py
from torchvision.models.utils import load_state_dict_from_url -> from torch.hub import load_state_dict_from_url
```

El fichero completo de _requirements_ es el siguiente.

```
torch==2.2.0
torchvision==0.17.0
pandas==2.2.0
addict==2.4.0
scikit-learn==1.4.0
opencv-python==4.9.0.80
pytorch_warmup==0.1.1
scikit-image==0.22.0
tqdm==4.66.2
p_tqdm==1.4.0
imgaug>=0.4.0
Shapely==1.7.0
ujson==1.35
yapf==0.40.2
albumentations==0.4.6
mmcv==1.2.5
pathspec==0.12.1
numpy==1.23.1
```

Con todo esto he conseguido correr el script `tools/detect.py` y hacer inferencia en mi GPU sobre el dataset CULane con todos los modelos para los que ofrece soporte. A continuación muestro un ejemplo de LaneATT (backbone ResNet18) sobre algunos frames de Test de CULane.

![](https://github.com/jamarma/tfm-muva/blob/main/wiki/febrero2024/example-landet-laneatt.gif)