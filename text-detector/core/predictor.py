from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import json
from models.desklib_detector import desklib_detector
from preprocessing.text_preprocessor import text_preprocessor
from fastapi import HTTPException
 
logger = logging.getLogger(__name__)
 
class TextPredictor:
    def _prepare_response(self, model_name, probabilities):
        """Prepare final response using averaged probability from all chunks."""
 
        avg_score = sum(probabilities) / len(probabilities)
        label = "fake" if avg_score >= 0.5 else "real"
 
        response = {
            "file_type_modality": "text",
            "model_name": model_name,
            "label": label,
            "score": avg_score
        }
 
        return response
 
 
    def predict(self, text_bytes: bytes, filename: str):
        try:
            # Step 1: Extract text from the uploaded file
            full_text = text_preprocessor.extract_text(text_bytes, filename)
            full_text = full_text.strip() # remove leading + ending spaces and /n from texts
           
            # Step 2 : Tokenize full text once for chunking
            tokens = desklib_detector.tokenizer.tokenize(full_text)
            token_count = len(tokens)
 
            # Token Limit Rules
            if token_count < 64:
                raise HTTPException(
                    status_code=400,
                    detail="Insufficient text for classification (less than 64 tokens)."
                )
 
            if token_count > 6000:
                raise HTTPException(
                    status_code=400,
                    detail="Text exceeds maximum token limit of 4096 tokens."
                )
           
            # Step 3 : Chunking logic
            CHUNK_SIZE = 768
            chunks = []
 
            # Split into hard chunks (0–768, 769–1536, ...)
            for i in range(0, token_count, CHUNK_SIZE):
                chunk_tokens = tokens[i:i + CHUNK_SIZE]
                chunk_text = desklib_detector.tokenizer.convert_tokens_to_string(chunk_tokens)
                chunks.append(chunk_text)
 
            logger.info(f"Total chunks created: {len(chunks)}")
 
            # Step 4 : Process each chunk and collect probabilities
            probabilities = []
            with ThreadPoolExecutor(max_workers=4) as executor:
                future_to_idx = {
                    executor.submit(desklib_detector.predict, chunk): idx
                    for idx, chunk in enumerate(chunks)
                }
 
                # keep chunks in correct order
                results_buffer = [None] * len(chunks)
 
                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
 
                    try:
                        result = future.result()
                        results_buffer[idx] = result.get("score")
 
                    except Exception as e:
                        raise Exception(f"Model inference failed on chunk {idx+1}: {e}")
 
            probabilities = results_buffer
            logger.info(f"Collected probabilities: {probabilities}")
           
            # Step 5: Format the final response USING Probabilities Vector
            final_response = self._prepare_response("DeskLib-detector", probabilities)
 
            logger.info(f"FINAL OUTPUT JSON: {json.dumps(final_response, indent=2)}")
            return final_response
 
        except HTTPException:
            # Re-raise HTTPExceptions from the preprocessor to be handled by the API layer
            raise
        except Exception as e:
            logger.error(f"Error during text prediction pipeline for file '{filename}': {e}", exc_info=True)
            # Raise a generic HTTPException for other errors
            raise HTTPException(status_code=500, detail=f"An internal error occurred during prediction: {e}")
 
# Singleton instance
predictor = TextPredictor()