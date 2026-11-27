import json

file_names = ['outputs/bias_adapted_test.json','outputs/bias_adapted_batch1.json', 
              'outputs/bias_adapted_batch2.json', 'outputs/bias_adapted_batch3.json']

combined_data = []

for file_name in file_names:
    try:
        with open(file_name, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
            if isinstance(data, list):
                combined_data.extend(data)
            else:
                combined_data.append(data)
                
    except FileNotFoundError:
        print(f"Warning: {file_name} not found.")
    except json.JSONDecodeError:
        print(f"Error: {file_name} is not a valid JSON file.")


for index, entry in enumerate(combined_data, start=1):
    if isinstance(entry, dict) and 'questionid' in entry:
        entry['questionid'] = index


output_filename = 'outputs/bias_adapted_merged.json'
with open(output_filename, 'w', encoding='utf-8') as f:
    json.dump(combined_data, f, ensure_ascii=False, indent=2)

print(f"Successfully combined files into {output_filename}!")
print(f"Updated question IDs from 1 to {len(combined_data)}.")