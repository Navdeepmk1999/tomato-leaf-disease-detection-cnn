# Tomato Leaf Disease Detection using CNN

![Python](https://img.shields.io/badge/Python-3.8-blue)
![Framework](https://img.shields.io/badge/Framework-Flask-red)
![ML](https://img.shields.io/badge/Library-TensorFlow%20%7C%20Keras-orange)

##  Project Overview
This project utilizes Deep Learning techniques to detect and classify tomato leaf diseases. By analyzing leaf images, the system helps farmers identify diseases early, reducing crop loss and dependence on manual agricultural consulting.

The model was trained on the **PlantVillage dataset** and deployed using a Python **Flask** web application.

##  Models Implemented
We implemented and compared three Convolutional Neural Network (CNN) architectures:
1.  **VGG16** (Selected for final deployment due to high accuracy)
2.  **InceptionV3**
3.  **MobileNetV2** (Lightweight alternative)

##  Results & Performance
Based on our testing, **VGG16** provided the most consistent results for this specific dataset.

| Model | Accuracy | Loss |
| :--- | :--- | :--- |
| **VGG16** | **~90%** | **Low** |
| InceptionV3 | ~85% | Moderate |
| MobileNetV2 | ~67% | High |

### Accuracy Graphs
<p float="left">
  <img src="static/accuracy_graphs/Accuracy_vgg16.png" width="250" />
  <img src="static/accuracy_graphs/Accuracy_inception.png" width="250" /> 
  <img src="static/accuracy_graphs/Accuracy_mobile_net_250_epoch.png" width="250" />
</p>

##  Tech Stack
* **Deep Learning:** TensorFlow, Keras
* **Image Processing:** OpenCV, NumPy
* **Web Framework:** Flask
* **Frontend:** HTML, CSS, Bootstrap
* **Visualization:** Matplotlib

##  How to Run
1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/Tomato-Leaf-Disease-Detection-CNN.git](https://github.com/YOUR_USERNAME/Tomato-Leaf-Disease-Detection-CNN.git)
    cd Tomato-Leaf-Disease-Detection-CNN
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the application:**
    ```bash
    python app.py
    ```

4.  **Access the Web UI:**
    Open your browser and go to `http://127.0.0.1:5000/`

##  Project Structure
* `models/`: Contains the colab notebooks used for training.
* `templates/`: HTML files for the User Interface.
* `app.py`: The main Flask application script.

