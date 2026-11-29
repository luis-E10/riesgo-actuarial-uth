# Predicción de riesgo actuarial

Luis Eduardo Sagastume Rodríguez · UTH · Computación en la Nube

Aplicación académica con K-means, SVM y explicaciones de Groq.
La app entrena ambos modelos al iniciar con el archivo insurance.csv.

## Ejecutar en Windows

    py -m pip install -r requirements.txt
    py -m streamlit run app.py

## Desplegar en Streamlit Community Cloud

Coloca los cuatro archivos en la raíz del repositorio de GitHub.
Selecciona app.py como archivo principal al desplegar.
Para habilitar Groq, configura esta variable en Secrets de Streamlit:

    GROQ_API_KEY = "tu_clave_privada"

Guarda la clave en Secrets y mantenla fuera del repositorio.

Fuente pública de los datos: https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv
