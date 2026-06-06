def load_prompt(prompt_name):
    with open(f"prompts/{prompt_name}.txt", "r", encoding="utf-8") as file:
        return file.read()
    
#-----------breakdown-----------------
#🔍 Breakdown
#prompt_name → Name of the prompt file (without .txt)
#Opens the file from prompts/ folder
#Reads the content
#Returns it as a string
#-------------------------------------------