'''
Resolver for Speaker Role Tagging with Vision.
Runs a local vLLM model in-process.
'''

# Imports
import sys
import os
import argparse
from pathlib import Path
import json
from tqdm.auto import tqdm

from utils.video_chunking_utils import extract_window_clip, delete_clip, keep_utterances_in_window


VIDEO_CHUNK_DELTA = 10.0

# local media pah is current directory since we are passing absolute paths to videos, but we want to make sure vLLM can access them
LOCAL_MEDIA_PATH = os.getcwd()

def load_json(x):
    with open(x,'r') as f:
        tmp = json.load(f)
    return tmp

# Model specific parameters

def vllm_inference(content,model,sampling_params):
    conversation = [{
    "role": "user",
    "content": content,
    }]

    outputs = model.chat(
        conversation,
        sampling_params=sampling_params,
        chat_template_kwargs = {"enable_thinking": False},
    )
    return outputs[0].outputs[0].text


def process_sample_per_utterance(
        predicted_trx,
        utterance_index,
        video_path,
        video_chunk_delta=10
        ):
    """
    Process a single utterance for Qwen3 vl format.
    Adapted to vLLM openai chat format
    Works with chunked window around utterance to reduce context length.
    
    Args:
        sample: Dictionary containing 'speaker_faces', 'video_path', 'transcript_input'
        utterance_index: Index of the specific utterance to analyze
        chunked_video_path chunked video path to use instead of full video (for context length reduction)
    
    Returns:
        Content list ready for Qwen model
    """
    content = []
    
    # crop transcript to window around utterance
    T = (predicted_trx[utterance_index-1]['start'] + predicted_trx[utterance_index-1]['end']) / 2.0
    delta = max(video_chunk_delta, (predicted_trx[utterance_index-1]['end'] - predicted_trx[utterance_index-1]['start']) )  # at least 15s context
    predicted_trx = keep_utterances_in_window(
        predicted_trx,
        T=T,
        delta=delta)
    
    # Create the per-utterance prompt
    utterance_prompt = create_per_utterance_prompt_resolver(
        predicted_trx, utterance_index)
    
    content.append({
        'type': 'text',
        'text': utterance_prompt
    })

    
    video_url = f"file://{video_path}"
    
    # Add video
    content.append({
        "type": "video_url",
        "video_url": {"url": video_url}})
    
    return content

## Data functions

def data_dict_from_folder(data_folder):
    '''
    Takes preprocessed folder of TV-MMPC with aligned transcripts and facecrops, 
    and return a dataset to prompt VLMs to answer complete the json.
    29-03-26 
        - updated to return bbox
        - now it returns a dictionary with the clip name as a key
    
    '''

    dataset = {}

    # iterate over data and load elements
    for folder in os.listdir(data_folder):

        print(folder)

        folder_path = os.path.join(data_folder,folder)

        #skip if it isnt a folder
        if not os.path.isdir(folder_path):
            continue
        
        #load all elements into dict
        sample = {}

        ## transcripts
        trx_path  = os.path.join(folder_path,'processed_transcripts.json')
        if not Path(trx_path).is_file():
            continue

        sample['name'] = folder
        sample['annotations'] = load_json(trx_path)
        
        ## facecrops
        if Path(os.path.join(folder_path,'face_crops')).is_dir(): #tv-mmpc original setting
            sample['speaker_faces'] = {spk[:-4]:os.path.join(folder_path,f'face_crops/{spk}') for spk in os.listdir(os.path.join(folder_path,'face_crops')) if 'peaker' in spk}
            sample['info'] = load_json(os.path.join(folder_path,'preprocessing_info.json'))
        else:
            sample['speaker_faces'] = {spk[:-4]:os.path.join(folder_path,f'faces/{spk}') for spk in os.listdir(os.path.join(folder_path,'faces')) if 'peaker' in spk}
            sample['info'] = {'anonymized_speakers_with_face_crops':list(sample['speaker_faces'].keys())}
        ## video_path
        # sample['video_path'] = os.path.join(folder_path,f'{folder}.mp4')
        sample['video_path_bbox'] = os.path.join(folder_path,f'{folder}_bbox.mp4')

        dataset[folder] = sample

    for sample in dataset.values():
        sample['transcript_input'] = [{
            'line_index': x['index'], 
            'text': x['text'], 
            'start_time': x['start'], 
            'end_time': x['end']} for x in sample['annotations']]
        
    return dataset

def parse_model_response_from_preds(
        response_text, 
        original_subtitle
        ):
    
    """
    Parse the model's JSON response and format it according to the desired output structure.
    
    Args:
        response_text: Raw response from the model
        original_subtitle: Original subtitle dictionary with timing info
        
    Returns:
        Formatted prediction dictionary
    """

    try:
        # Parse JSON response
        if isinstance(response_text, str):
            # Find JSON in the response (in case there's extra text)
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            if start_idx != -1 and end_idx > start_idx:
                json_str = response_text[start_idx:end_idx]
                prediction = json.loads(json_str)
            else:
                raise ValueError("No JSON found in response")
        else:
            prediction = response_text
        
        # Format according to desired output structure
        formatted_prediction = {
            'index': prediction.get('index', original_subtitle.get('index')),
            'text': original_subtitle.get('text', ''),
            'start': original_subtitle.get('start', 0.0),
            'end': original_subtitle.get('end', 0.0),
            'speaker': prediction.get('speaker', 'unknown'),
            'addressees': prediction.get('addressees', []),
        }
        
        return formatted_prediction
        
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        print(f"Error parsing response: {e}")
        print(f"Response was: {response_text}")
        
        # Return a default structure if parsing fails
        return {
            'index': original_subtitle.get('index', 0),
            'text': original_subtitle.get('text', ''),
            'start': original_subtitle.get('start', 0.0),
            'end': original_subtitle.get('end', 0.0),
            'speaker': 'unknown',
            'addressees': []
        }
    
## Prompt formatting

def create_per_utterance_prompt_resolver(all_subtitles, target_utterance_index):
    """
    Create a prompt that provides converational context but asks about a specific utterance.
    """
    # Find the target utterance
    target_utterance = None
    for subtitle in all_subtitles:
        if subtitle['index'] == target_utterance_index:
            target_utterance = subtitle
            break
    
    if target_utterance is None:
        raise ValueError(f"Utterance with index {target_utterance_index} not found")
    
    # Create context with all subtitles
    context_subtitles = []
    for subtitle in all_subtitles:
        marker = " --> TARGET <--" if subtitle['index'] == target_utterance_index else ""
        context_subtitles.append(
            f"Line {subtitle['index']} | Predicted Speaker is \"{subtitle['speaker']}\": \"{subtitle['text']}\" "
            f"(Time: {subtitle['start']:.3f}-{subtitle['end']:.3f}s){marker}"
        )
    
    prompt = f"""You are analyzing a conversation. Below you see the full conversational context, but you need to analyze ONLY the utterance marked with "TARGET".

Full Conversation Context:
{chr(10).join(context_subtitles)}

ANALYZE ONLY THIS TARGET UTTERANCE:
Line {target_utterance['index']}: "{target_utterance['text']}" (Time: {target_utterance['start']:.3f}-{target_utterance['end']:.3f}s)

You have been provided with initial estimates of the speaker for this utterance, but it may be incorrect. Use the the visual information from the video and conversational cues to determine the following:
For this specific utterance, determine:
1. **Speaker**: Who is speaking this line (If the initial estimate is incorrect, correct it)?
2. **Addressees**: Who is being directly addressed? (Use eye contact, body orientation, dialogue context, reactions)

Provide your answer in this exact JSON format:
{{
    "index": {target_utterance['index']},
    "speaker": "speaker 1",
    "addressees": ["speaker 2", "speaker 3"],
}}

You must choose speaker names from the participants shown in the face bounding boxes of the video. Use "none" for empty addressees/side_participants if applicable."""

    return prompt


# main function

def resolve_predictions_single_clip(
    preds, 
    video_bbox_path, 
    model, 
    sampling_params, 
    chunk_delta=VIDEO_CHUNK_DELTA, 
    temp_out = "temp_output"):
    predictions_resolved = []


    for line in preds:

        utterance_index = line['index']
        # Create content for this specific utterance
        # Chunk video around utterance time
        T = (line['start'] + line['end']) / 2.0
        delta = max(chunk_delta, (line['end'] - line['start']) )  # at least 15s context
        chunked_video_path = extract_window_clip(
            video_path=video_bbox_path,
            T=T,
            delta=delta,
            out_dir=temp_out,
            accurate=False)

        content = process_sample_per_utterance(
            preds, 
            utterance_index, 
            chunked_video_path)
        
        # return answer from model
        response = vllm_inference(content,model,sampling_params) #model_function(content)
        
        # Parse and format the response
        prediction = parse_model_response_from_preds(response, line)
        predictions_resolved.append(prediction)

        # once done, clean up chunked video files
        delete_clip(chunked_video_path)
        # break after first utterance for testing

    return predictions_resolved

def main():

    parser = argparse.ArgumentParser(description='Resolver for Speaker Role Tagging with Vision')
    parser.add_argument('--video_bbox_path', type=str, required=True, help='Path to the bounding-box annotated video file')
    parser.add_argument('--drafter_output_path', type=str, required=True, help='Path to the drafter output JSON file')
    parser.add_argument('--chunk_delta', type=float, default=VIDEO_CHUNK_DELTA, help='Video chunk delta in seconds (default: %(default)s)')
    parser.add_argument('--output', type=str, default='output_resolved', help='Output folder name (default: %(default)s)')
    parser.add_argument('--model', type=str, default='Qwen/Qwen3.5-27B', help='Model name/path (default: %(default)s)')
    args = parser.parse_args()

    # load model and processor

    model_path = args.model
    
    output_path = args.output
    chunk_delta = args.chunk_delta

    # name (video name without '_bbox.mp4')
    name = Path(args.video_bbox_path).stem.replace('_bbox','')

    # load drafter predictions data
    preds_path = os.path.join(args.drafter_output_path)
    with open(preds_path,'r') as f:
        preds = json.load(f)

    from vllm import LLM, SamplingParams

    sampling_params = SamplingParams(temperature=0.7, max_tokens=512)

    model = LLM(
        model = model_path,
        allowed_local_media_path = LOCAL_MEDIA_PATH,
        tensor_parallel_size = 1,
    )

    #dictionary to save predictions
    resolved_preds = resolve_predictions_single_clip(
        preds, 
        args.video_bbox_path, 
        model, 
        sampling_params, 
        chunk_delta=chunk_delta, 
        temp_out="temp_output"
        )
        
    print(f"Resolved predictions for clip {name}:")
    #save in output path (create folder if it doesnt exist)
    os.makedirs(os.path.join(output_path,f'{name}'), exist_ok=True)
    with open(os.path.join(output_path,f'{name}',f'{name}_resolved_transcripts.json'),'w') as f:
        json.dump(resolved_preds, f, indent=2) 

if __name__=='__main__':
    main()
