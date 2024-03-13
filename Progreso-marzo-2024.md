![](https://github.com/jamarma/tfm-muva/blob/main/wiki/marzo2024/banner.png)

## Ejecución de LaneATT en Jetson Xavier NX

Voy a intentar ejecutar el modelo de detección de carril LaneATT probado en [esta sección de febrero](https://github.com/jamarma/tfm-muva/wiki/Progreso-febrero-2024#laneatt) en una Jetson Xavier NX.

He escrito una guía de cómo instalar Pytorch en la Jetson Xavier NX con JetPack 5.1.2.

> [Guía de instalación de Pytorch en NVIDIA Jetson](https://github.com/jamarma/tfm-muva/wiki/Instalaci%C3%B3n-de-Pytorch-en-NVIDIA-Jetson)

Tras toda la instalación, he logrado hacer funcionar el detector de carril LaneATT en la Jetson con un vídeo propio. Procesando todos los frames del vídeo, ha corrido a unos 6 FPS.

![](https://github.com/jamarma/tfm-muva/blob/main/wiki/marzo2024/jetson_video_test_1.gif)

