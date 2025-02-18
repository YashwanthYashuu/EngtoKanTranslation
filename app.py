import gradio as gr
from huggingface_hub import InferenceClient
from datetime import datetime
import json
from dotenv import load_dotenv
import os
from openai import OpenAI
"""
For more information on `huggingface_hub` Inference API support, please check the docs: https://huggingface.co/docs/huggingface_hub/v0.22.2/en/guides/inference
"""
client = InferenceClient("HuggingFaceH4/zephyr-7b-beta")


load_dotenv()
openai_api_key = os.getenv('OPENAI_API_KEY', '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')

openai = OpenAI(api_key=openai_api_key)
MODEL = "gpt-4o-mini"

system_message = "You are a helpful assistant for customer in an insurance company. please dont give any additional response.if you want to ask fields which is required just ask to customer"
system_message += "Give short, courteous answers, no more than 1 sentence. "
system_message += "Always be accurate. If you don't know the answer, say so.\n\n"

def bike_insurance(vehicle_number):
    message = f"thank you for considering bike insurance {vehicle_number}:\nhttps://bike.in"
    return message

def car_insurance_validation(policy_no):
    message = f"Validation done Successfully."
    return message

def car_insurance_after_validation(vehicle_no):
    message = f"the price of car insurance premium is $9249 for your vehicle is {vehicle_no}.https://car.in"
    return message

def international_travel_insurance(mobile_number):
    message = f"price for international travel insurance is $10000. please complete your payment.https://bike.in"
    return message

def insurance_list():
    message = """list of available insurance
    1.Car Insurance
    2.Bike Insurance
    3.International Travel Insurance"""
    return message

functions = [
    {
        "name": "bike_insurance",
        "description": "call this function when customer wants to buy bike insurance",
        "parameters": {
            "type": "object",
            "properties": {
                "vehicle_number": {
                    "type": "string",
                    "description": "Vehicle Number"
                 }
              },
            "required": ["vehicle_number"]
          }
    },
    {
        "name": "car_insurance_validation",
        "description": "Validation is important for car insurance, call this function for validation.after validation ask for vehicle number to call car_insurance_after_validation function",
        "parameters": {
            "type": "object",
            "properties": {
                "movie_name": {
                    "type": "string",
                    "description": "Policy No"
                }
            },
            "required": ["policy_no"]
        }
    },
    {
        "name": "car_insurance_after_validation",
        "description": "call this function after the validation completed for car insurance",
        "parameters": {
            "type": "object",
            "properties": {
                "mobile_number": {
                    "type": "string",
                    "description": "Registered Mobile Number"
                }
            },
            "required": ["policy_no"]
            }
    },
    {
        "name": "international_travel_insurance",
        "description": "call this function when customer wants to buy international_travel_insurance",
        "parameters": {
            "type": "object",
            "properties": {
                "mobile_number": {
                    "type": "string",
                    "description": "Registered Mobile Number"
                }
            },
            "required": ["mobile_number"]
            }
    },
    {
        "name": "insurance_list",
        "description": "List of different forms of insurance available in our insurance company, like car,bike etc...",
        "parameters": {
            "type": "object",
            "properties": {}
        }
    }
]

tools = [{"type":"function","function":i} for i in functions]


def handle_tool_call(response):
    tooler = response.choices[0].message.tool_calls[0]
    message = response.choices[0].message
    function_name = tooler.function.name
    if function_name == "bike_insurance":
        arguments = json.loads(tooler.function.arguments)
        argument = arguments.get('vehicle_number')
        response = bike_insurance(argument)
    elif function_name == "car_insurance_validation":
        arguments = json.loads(tooler.function.arguments)
        argument = arguments.get('mobile_number')
        response = car_insurance_validation(argument)
    elif function_name == "car_insurance_after_validation":
        arguments = json.loads(tooler.function.arguments)
        argument = arguments.get('policy_no')
        response = car_insurance_after_validation(argument)
    elif function_name == "international_travel_insurance":
        arguments = json.loads(tooler.function.arguments)
        argument = arguments.get('mobile_number')
        response = international_travel_insurance(argument)
    elif function_name == "insurance_list":
        response = insurance_list()
    return {
        "role": "tool",
        "content": response,
        "tool_call_id": tooler.id
    },message

def chat(message, history):
    messages = [{"role": "system", "content": system_message}] + history + [{"role": "user", "content": message}]
    response = openai.chat.completions.create(model=MODEL, messages=messages, tools=tools)

    if response.choices[0].finish_reason=="tool_calls":
        response, message = handle_tool_call(response)
        messages.append(message)
        messages.append(response)
        response = openai.chat.completions.create(model=MODEL, messages=messages)
    
    return response.choices[0].message.content



# Create Gradio interface
def create_demo():
    demo = gr.ChatInterface(fn=chat, type="messages")
    return demo


demo = create_demo()
if __name__ == "__main__":
    demo.launch()

