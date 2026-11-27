import json
import os

file_names = [
    'outputs/awareness_adapted_batch_0_100.json',
    'outputs/awareness_adapted_batch_100_300.json',
    'outputs/awareness_adapted_batch_300_900.json'
]

combined_data = []

for file_name in file_names:
    try:
        with open(file_name, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
            # If the file is a list of questions, extend our main list
            if isinstance(data, list):
                combined_data.extend(data)
            # If the file is just one single question object, append it
            else:
                combined_data.append(data)
                
    except FileNotFoundError:
        print(f"Warning: {file_name} not found.")
    except json.JSONDecodeError:
        print(f"Error: {file_name} is not a valid JSON file.")

# Update IDs starting from 1
for index, entry in enumerate(combined_data, start=1):
    if isinstance(entry, dict):
        entry['questionid'] = index

# Save the merged file
output_filename = 'outputs/awareness_adapted_merged.json'
with open(output_filename, 'w', encoding='utf-8') as f:
    json.dump(combined_data, f, ensure_ascii=False, indent=2)

print(f"Successfully combined {len(file_names)} files into {output_filename}!")
print(f"Total entries: {len(combined_data)}")
print(f"Updated question IDs from 1 to {len(combined_data)}.")