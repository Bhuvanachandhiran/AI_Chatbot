from flask import Flask, request, render_template
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

app = Flask(__name__)

# Load fine-tuned model and tokenizer
model_name = "./finetuned_dialogpt"
tokenizer = AutoTokenizer.from_pretrained(model_name)
# Explicitly set pad_token
if tokenizer.pad_token is None:
    tokenizer.pad_token = "[PAD]"  # Use a distinct pad token
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})
model = AutoModelForCausalLM.from_pretrained(model_name)
model.config.pad_token_id = tokenizer.convert_tokens_to_ids("[PAD]")

@app.route("/", methods=["GET", "POST"])
def chatbot():
    user_message = ""
    bot_response = ""
    if request.method == "POST":
        user_message = request.form["message"]
        # Encode with attention mask
        inputs = tokenizer(
            user_message + tokenizer.eos_token,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            return_attention_mask=True
        )
        # Generate response
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=1000,
            pad_token_id=tokenizer.convert_tokens_to_ids("[PAD]")
        )
        bot_response = tokenizer.decode(outputs[:, inputs["input_ids"].shape[-1]:][0], skip_special_tokens=True)
    return render_template("chatbot.html", user_message=user_message, bot_response=bot_response)

if __name__ == "__main__":
    app.run(debug=True)