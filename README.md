# Skin Cancer Detection Web Application

This web application uses a Convolutional Neural Network (CNN) trained on the ISIC 2020 dataset to detect and classify skin lesions into 9 different categories of skin conditions, including melanoma and other types of skin cancer.

## Features

- Upload and analyze skin lesion images
- Real-time image analysis with a CNN model
- Display prediction results with confidence scores
- Store and view history of previous analyses
- Responsive design for desktop and mobile devices

## Technologies Used

- **Frontend**: HTML, CSS, JavaScript
- **Backend**: Python, Flask
- **Machine Learning**: PyTorch, CNN
- **Database**: JSON file storage
- **Image Processing**: PIL, torchvision

## Requirements

- Python 3.6+
- PyTorch 1.8.0+
- Flask 2.0.0+
- And other dependencies listed in `requirements.txt`

## Installation

1. Clone this repository
2. Navigate to the project directory
3. Install the required packages:

```bash
pip install -r requirements.txt
```

## Training the Model

Before running the web application, you need to train the model using the ISIC 2020 dataset:

```bash
python train_model.py
```

This will train the CNN model and save it to the `models` directory.

## Running the Application

After training the model, you can run the web application:

```bash
python app.py
```

The application will be available at `http://localhost:5000`.

## Project Structure

```
skin_cancer_app/
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── main.js
│   └── images/
├── templates/
│   ├── index.html
│   ├── about.html
│   └── history.html
├── models/
│   ├── cnn_model.py
│   └── skin_cancer_model.pth (generated after training)
├── data/
│   └── database.json (generated during usage)
├── utils/
├── app.py
├── train_model.py
└── requirements.txt
```

## Important Notes

- This tool is for educational purposes only and is not a replacement for professional medical advice.
- Always consult with a healthcare professional for proper diagnosis and treatment.
- The predictions made by this system should not be used to make decisions about your health.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgements

- The ISIC 2020 dataset for providing labeled skin lesion images
- PyTorch team for the deep learning framework
- Flask team for the web framework 