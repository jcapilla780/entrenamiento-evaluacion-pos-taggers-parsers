# Entrenamiento y Evaluación de PoS Taggers y Parsers

Proyecto desarrollado para la asignatura **Métodos Empíricos de Procesamiento del Lenguaje Natural** del **Máster Universitario en Investigación en Inteligencia Artificial (UIMP)**.

## Descripción

El objetivo de este proyecto es implementar, entrenar y evaluar diferentes técnicas de etiquetado morfosintáctico (Part-of-Speech Tagging) y parsing de dependencias utilizando corpus de **Universal Dependencies**.

El proyecto incluye:

- Etiquetado morfosintáctico con modelos preentrenados.
- Entrenamiento de un etiquetador basado en Modelos Ocultos de Markov (HMM).
- Entrenamiento de un etiquetador neuronal BiLSTM.
- Entrenamiento y evaluación de parsers de dependencias mediante UDPipe.
- Entrenamiento y evaluación de parsers de dependencias mediante Stanza.
- Experimento de parsing de dependencias bilingüe basado en la metodología propuesta por Vilares et al. (ACL 2016).

## Estructura del proyecto

```
common/
ejercicio_1/
ejercicio_3/
ejercicio_4/
results/
tools/
memoria.pdf
requirements.txt
```

## Tecnologías utilizadas

- Python 3
- spaCy
- NLTK
- PyTorch
- UDPipe
- Stanza
- Universal Dependencies

## Instalación

Instalar las dependencias del proyecto:

```bash
pip install -r requirements.txt
```

En caso de no disponer de UDPipe, ejecutar:

```bash
python tools/download_udpipe.py
```

## Ejecución

Cada ejercicio dispone de su propio pipeline para reproducir los experimentos.

## Resultados

Los resultados obtenidos durante los experimentos se almacenan en la carpeta:

```
results/
```

Incluyendo:

- métricas de evaluación
- tablas
- figuras

## Memoria

La memoria del proyecto se encuentra en el archivo:

```
memoria.pdf
```

## Referencias

- Universal Dependencies: https://universaldependencies.org
- UDPipe: https://ufal.mff.cuni.cz/udpipe
- Stanza: https://stanfordnlp.github.io/stanza/
- spaCy: https://spacy.io
- NLTK: https://www.nltk.org
- PyTorch: https://pytorch.org

## Autor

Javier Capilla