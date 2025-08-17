# AI Chatbot: Question-Answering with DialoGPT and SQuAD 2.0

## Overview

This project is an AI-powered chatbot built as part of a 6-week AI/ML portfolio to demonstrate proficiency in natural language processing (NLP), model fine-tuning, and web deployment. The chatbot uses `microsoft/DialoGPT-small`, fine-tuned with the SQuAD 2.0 dataset to provide accurate answers to factual, conceptual, and unanswerable questions. The application is built with Flask for a user-friendly web interface and is designed to be deployed on platforms like Render or PythonAnywhere.

### Features

- **Factual Question-Answering:** Answers questions like "Who discovered penicillin?" using SQuAD 2.0’s Wikipedia-based contexts.
- **Unanswerable Question Handling:** Gracefully handles questions with no answer (e.g., "What is Cleopatra’s favorite food?").
- **Web Interface:** Built with Flask for easy interaction via a browser.
- **Efficient Fine-Tuning:** Uses LoRA (Low-Rank Adaptation) to fine-tune DialoGPT efficiently on limited hardware.
- **Scalable Deployment:** Ready for hosting on cloud platforms.

## Project Structure

```
AI_Chatbot/
├── app.py                 # Flask app for chatbot interface
├── finetune_chatbot.py    # Script to fine-tune DialoGPT with SQuAD 2.0
├── templates/
│   └── chatbot.html       # HTML template for Flask interface
├── finetuned_dialogpt/    # Fine-tuned model and tokenizer
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## Installation

### Clone the Repository

```bash
git clone https://github.com/your-username/AI_Chatbot.git
cd AI_Chatbot
```

### Set Up Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

**Key dependencies:**
- flask==3.0.3
- transformers==4.46.0
- datasets==3.0.1
- peft==0.13.0
- torch==2.4.1
- torchvision==0.19.1

## Fine-Tuning the Model

The chatbot was fine-tuned using the SQuAD 2.0 dataset ([rajpurkar/squad_v2](https://huggingface.co/datasets/rajpurkar/squad_v2)) to enhance factual question-answering.

**Run Fine-Tuning:**
```bash
python finetune_chatbot.py
```
- Uses 5000 samples, 3 epochs, and LoRA for efficiency.
- Saves model to `./finetuned_dialogpt`.

**Training Details:**
- **Dataset:** SQuAD 2.0 (130k+ QA pairs, Wikipedia-based).
- **Model:** microsoft/DialoGPT-small.
- **Hardware:** CPU-compatible (GPU recommended for faster training).

## Running the Chatbot

**Start the Flask App:**
```bash
python app.py
```
Runs on [http://127.0.0.1:5000](http://127.0.0.1:5000).

**Test Questions:**
- Factual: `"Who discovered penicillin?"` (Expected: `"Alexander Fleming"`)
- Conceptual: `"What does special relativity describe?"` (Expected: `"The relationship between space and time"`)
- Unanswerable: `"What is Cleopatra’s favorite food?"` (Expected: `"No answer available"`)
- Local Context: `"What is the capital of Tamil Nadu?"` (Expected: `"Chennai"`)

## Deployment

### Render

- Push to GitHub.
- Create a Web Service on Render, set runtime to Python, and use:
  ```
  gunicorn app:app
  ```
- Set environment variable:
  ```
  HF_HUB_DISABLE_SYMLINKS_WARNING=true
  ```

### PythonAnywhere

- Upload files via Files tab.
- Install dependencies:
  ```
  pip install -r requirements.txt
  ```
- Configure Web App with `app.py`.

## Results

- **Current Performance:** Fine-tuned for 3 epochs on 5000 SQuAD 2.0 samples, improving factual QA over base DialoGPT.
- **Limitations:** Responses may lack depth for non-SQuAD topics (e.g., Tamil culture). Future work includes integrating TriviaQA or a Tamil QA dataset.

**Example:**
- Input: `"Who discovered penicillin?"`
- Output: `"Alexander Fleming"` (post-fine-tuning).

## Future Work

- **Day 33:** Build an English-Tamil translator using Helsinki-NLP/opus-mt-en-ta.
- **Day 34:** Deploy chatbot and translator on Render/PythonAnywhere.
- **Enhancements:** Add chat history for multi-turn conversations, fine-tune with TriviaQA for broader topics, or integrate a Tamil QA dataset.

## Tamil Translator (Week 5, Day 33 Example)

```python
from flask import Flask, request, render_template
from transformers import MarianMTModel, MarianTokenizer

app = Flask(__name__)

model_name = "Helsinki-NLP/opus-mt-en-ta"
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)

@app.route("/", methods=["GET", "POST"])
def translate():
    input_text = ""
    translated_text = ""
    if request.method == "POST":
        input_text = request.form["text"]
        inputs = tokenizer(input_text, return_tensors="pt", padding=True)
        translated = model.generate(**inputs)
        translated_text = tokenizer.batch_decode(translated, skip_special_tokens=True)[0]
    return render_template("translate.html", input_text=input_text, translated_text=translated_text)

if __name__ == "__main__":
    app.run(debug=True)
```

## Contact

- **GitHub:** Bhuvanachandhiran
- **LinkedIn:** www.linkedin.com/in/p-bhuvanachandhiran

**Portfolio Goal:** Showcase AI/ML skills for Chennai-based AI roles.
