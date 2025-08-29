# 🔬 Regression Studio by Pred  
**Interaktive ML-Analyse von CSV zu Vorhersage**

Dieses Repository enthält eine interaktive **Streamlit-App zur Regressionsmodellierung**.  
Ziel der App ist es, benutzerdefinierte CSV-Datensätze hochzuladen, zu analysieren, mit verschiedenen Regressionsverfahren zu modellieren und die Ergebnisse visuell aufzubereiten.

---

## 📌 Ziel des Projekts

Diese App unterstützt Data Scientists, Analyst:innen und Lernende dabei, einen vollständigen **Machine-Learning-Regressionsworkflow** durchzuführen – vom Datenimport über die Modellierung bis zur Evaluierung und zum Export.

Typische Anwendungsfälle:

- 📈 Vorhersage kontinuierlicher Zielgrößen (z. B. Preis, Umsatz, Energieverbrauch)
- 📊 Untersuchung von Datenverteilungen, Ausreißern und Verzerrungen
- 🧠 Training und Vergleich von Regressionsmodellen
- 💡 Interaktive Analyse und Interpretation der Modellleistung

---

## 🚀 Hauptfunktionen

### 1. 📁 **CSV-Upload & Datenvorschau**
- Upload beliebiger CSV-Dateien
- Automatische Trennererkennung
- Dynamische Auswahl der Zielvariable
- Anzeige von Datenstruktur und Typen

### 2. 🧼 **Preprocessing & Feature-Auswahl**
- Identifikation numerischer und kategorischer Merkmale
- Auswahl relevanter Eingabefeatures
- Label-Encoding kategorischer Merkmale

### 3. 🚨 **Ausreißer-Erkennung**
- Auswahl numerischer Spalten zur Detektion
- Methoden: IQR, Z-Score, IsolationForest
- Optionale Transformation mit Yeo-Johnson für Z-Score
- Visualisierung: Scatterplots, Boxplots, Histogramme

### 4. 🔄 **Skewness-Korrektur**
- Lokale Korrektur für Visualisierung
- Globale Yeo-Johnson-Transformation für Modelltraining
- Anzeige der Schiefe vor/nach Transformation

### 5. 🏗️ **Modellerstellung & Training**
- Auswahl verschiedener Regressionsalgorithmen:
  - Random Forest Regressor
  - Gradient Boosting Regressor
  - Ridge / Lasso / ElasticNet
- Parameteranpassung per Slider & Auswahlmenü
- Train/Test-Split mit konfigurierbarem Anteil
- Modelltraining auf Knopfdruck

### 6. 📊 **Leistungsanalyse**
- Anzeige von:
  - R² (Train/Test)
  - RMSE, MAE
  - Generalization Gap
- Optional: K-Fold Cross-Validation mit Boxplot
- Hinweis bei veralteten Ergebnissen (wenn Parameter geändert wurden)

### 7. 🖼️ **Visualisierungen**
- Vergleich: Actual vs. Predicted
- Residuenplot & Histogramm
- Feature-Wichtigkeiten / Modellkoeffizienten

### 8. 💾 **Modell-Export**
- Modell als `.joblib`-Datei herunterladen
- Automatischer Dateiname mit Datensatz und Modellname

---

## 🛠️ Verwendete Technologien

[![Python]][Python-url] . [![Streamlit]][Streamlit-url]  
[![Plotly]][Plotly-url] . [![scikit-learn]][Sklearn-url] . [![pandas]][Pandas-url]  

---

## ⚙️ Installation & Ausführung

### 🔧 Windows

```bash
git clone <repository-url>
cd <projektverzeichnis>
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run main.py
```

### 🍎 macOS / Linux

```bash
git clone <repository-url>
cd <projektverzeichnis>
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run main.py
```

---

## 👨‍💻 Beispielhafte Nutzung

- Analyse von Hauspreisen, Kundenumsätzen, Energiebedarf oder Produktionswerten  
- Identifikation und Ausschluss von Ausreißern  
- Untersuchung von Verzerrungen und Transformationen  
- Modellvergleich mit Evaluierung auf Testdaten  
- Export trainierter Modelle für die spätere Anwendung

---

## 📁 Projektstruktur

```bash
├── main.py              # Hauptstreamlit-App
├── requirements.txt     # Benötigte Python-Pakete
├── README.md            # Projektdokumentation
```

---

## 🧠 Hinweise

- Die App speichert Zustände über `st.session_state`, um den Workflow nachvollziehbar zu halten  
- Änderungen an Parametern lösen Warnungen aus, wenn das Modell nicht neu trainiert wurde  
- Ausreißererkennung dient **nur zur Visualisierung**, nicht zum Entfernen von Daten  
- Die globale Skewness-Korrektur hat direkten Einfluss auf das Modelltraining

---

<!-- CONTACT -->
## 📬 Kontakt

Bei Fragen oder Feedback gerne melden bei:  
[Predrag@LinkedIn](https://www.linkedin.com/in/predrag-trikic-6696a429/)  
[Predrag@GitHub](https://github.com/predragt565)  
[Predrag@Kaggle](https://www.kaggle.com/predragtrikic)  

---


<!-- <p align="right">(<a href="#readme-top">back to top</a>)</p> -->


<!--Open localhost with the port 5172: http://localhost:5173/<br>
In your case the port could be different.-->


<!-- ACKNOWLEDGMENTS -->

## Useful information

- [Python](https://www.python.org/)
- [Streamlit](https://streamlit.io/)
- [GitHub](https://github.com/)



<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS & IMAGES -->
<!-- https://www.markdownguide.org/basic-syntax/#reference-style-links -->

[product-screenshot]: images/screenshot.png
[Next.js]: https://img.shields.io/badge/next.js-000000?style=for-the-badge&logo=nextdotjs&logoColor=white
[Next-url]: https://nextjs.org/
[React.js]: https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB
[React-url]: https://reactjs.org/
[Vue.js]: https://img.shields.io/badge/Vue.js-35495E?style=for-the-badge&logo=vuedotjs&logoColor=4FC08D
[Vue-url]: https://vuejs.org/
[Angular.io]: https://img.shields.io/badge/Angular-DD0031?style=for-the-badge&logo=angular&logoColor=white
[Angular-url]: https://angular.io/
[Svelte.dev]: https://img.shields.io/badge/Svelte-4A4A55?style=for-the-badge&logo=svelte&logoColor=FF3E00
[Svelte-url]: https://svelte.dev/
[Laravel.com]: https://img.shields.io/badge/Laravel-FF2D20?style=for-the-badge&logo=laravel&logoColor=white
[Laravel-url]: https://laravel.com
[Bootstrap.com]: https://img.shields.io/badge/Bootstrap-563D7C?style=for-the-badge&logo=bootstrap&logoColor=white
[Bootstrap-url]: https://getbootstrap.com
[JQuery.com]: https://img.shields.io/badge/jQuery-0769AD?style=for-the-badge&logo=jquery&logoColor=white
[JQuery-url]: https://jquery.com
[Flask]: https://img.shields.io/badge/flask-%23000.svg?style=for-the-badge&logo=flask&logoColor=white
[Flask-url]: https://flask.palletsprojects.com/en/3.0.x/
[Chakra]: https://img.shields.io/badge/chakra-%234ED1C5.svg?style=for-the-badge&logo=chakraui&logoColor=white
[Chakra-url]: https://v2.chakra-ui.com/
[JavaScript]: https://img.shields.io/badge/javascript-%23323330.svg?style=for-the-badge&logo=javascript&logoColor=%23F7DF1E
[JavaScript-url]: https://developer.mozilla.org/en-US/docs/Web/JavaScript
[Python]: https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54
[Python-url]: https://www.python.org/
[Vite]: https://img.shields.io/badge/vite-%23646CFF.svg?style=for-the-badge&logo=vite&logoColor=white
[Vite-url]: https://vitejs.dev/
[Render]: https://img.shields.io/badge/Render-%46E3B7.svg?style=for-the-badge&logo=render&logoColor=white
[Render-url]: https://render.com/
[Power BI]: https://img.shields.io/badge/Power%20BI-F2C811?style=for-the-badge&logo=powerbi&logoColor=white  
[Power BI-url]: https://powerbi.microsoft.com/
[Jupyter]: https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white  
[Jupyter-url]: https://jupyter.org/
[Streamlit]: https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white
[Streamlit-url]: https://streamlit.io/
[GitHub]: https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white
[GitHub-url]: https://github.com/
[Python]: https://img.shields.io/badge/Python-3.9+-blue.svg  
[Python-url]: https://www.python.org  
[Streamlit]: https://img.shields.io/badge/Streamlit-1.25-orange.svg  
[Streamlit-url]: https://streamlit.io  
[Plotly]: https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white  
[Plotly-url]: https://plotly.com/python  
[scikit-learn]: https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white  
[Sklearn-url]: https://scikit-learn.org  
[pandas]: https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white
[Pandas-url]: https://pandas.pydata.org  

