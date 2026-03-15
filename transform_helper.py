from torchvision import transforms
import cv2
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt

def simple_crop(image, IMAGE_DIM=(200, 1500)):
    """Simple center crop transformation"""
    return transforms.CenterCrop(IMAGE_DIM)(image)

def extract_roi(image, debug=False):
    """
    Extract ROI from LFA test strip image using the two dark regions as anchors.
    Falls back to original image if detection fails.
    """
    try:
        # Convert PIL Image to numpy array
        image_np = np.array(image)
        
        # Convert to grayscale
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Use thresholding to identify dark regions
        _, thresh = cv2.threshold(blurred, 80, 255, cv2.THRESH_BINARY_INV)
        
        # Apply morphological operations to connect components
        kernel = np.ones((3,15), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if debug:
            debug_image = image_np.copy()
            cv2.drawContours(debug_image, contours, -1, (255, 0, 0), 2)
            plt.figure(figsize=(10, 5))
            plt.imshow(cv2.cvtColor(debug_image, cv2.COLOR_BGR2RGB))
            plt.title('All Contours')
            plt.axis('off')
            plt.show()
        
        # Filter contours based on area and shape
        valid_boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            aspect_ratio = w / h if h != 0 else 0
            solidity = area / (w * h) if w * h != 0 else 0
            
            # Criteria for valid boxes
            if (500 < area < 50000 and 
                aspect_ratio < 3 and 
                solidity > 0.5):
                valid_boxes.append((x, y, w, h))
        
        if len(valid_boxes) >= 2:
            # Sort boxes by x-coordinate
            valid_boxes.sort(key=lambda box: box[0])
            
            # Find the leftmost and rightmost boxes
            left_boxes = valid_boxes[:len(valid_boxes)//2]
            right_boxes = valid_boxes[len(valid_boxes)//2:]
            
            if left_boxes and right_boxes:
                # Calculate bounding coordinates
                left_x = min(box[0] for box in left_boxes)
                left_y = min(box[1] for box in left_boxes)
                left_h = max(box[1] + box[3] for box in left_boxes) - left_y
                
                right_x = max(box[0] + box[2] for box in right_boxes)
                right_y = min(box[1] for box in right_boxes)
                right_h = max(box[1] + box[3] for box in right_boxes) - right_y
                
                # Calculate the full strip coordinates
                x = left_x
                y = min(left_y, right_y)
                w = right_x - left_x
                h = max(left_h, right_h)
                
                # Add padding
                padding_x = int(w * 0.1)
                padding_y = int(h * 0.2)
                
                x = max(0, x - padding_x)
                y = max(0, y - padding_y)
                w = min(image_np.shape[1] - x, w + 2*padding_x)
                h = min(image_np.shape[0] - y, h + 2*padding_y)
                
                # Extract ROI
                roi = image_np[y:y+h, x:x+w]
                return Image.fromarray(roi.astype('uint8'))
        
        if debug:
            print(f"Found {len(valid_boxes)} valid boxes, need at least 2")
        return image
        
    except Exception as e:
        if debug:
            print(f"ROI extraction failed: {str(e)}")
        return image

def enhance_image(image):
    """
    Apply CLAHE enhancement to the image
    """
    # Convert PIL Image to numpy array
    image_np = np.array(image)
    
    # Apply CLAHE
    lab = cv2.cvtColor(image_np, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl,a,b))
    enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
    
    # Convert back to PIL Image
    return Image.fromarray(enhanced.astype('uint8'))

def trform(IMAGE_DIM=(350, 1500)):
    """
    Combined transformation pipeline:
    1. Try ROI extraction (falls back to original image if fails)
    2. Apply center crop
    3. Enhance image
    4. Convert to tensor and normalize
    """
    transformer = transforms.Compose([
        transforms.Lambda(extract_roi),
        transforms.Lambda(lambda x: simple_crop(x, IMAGE_DIM)),
        transforms.Lambda(enhance_image),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    return transformer

def invTF():
    """
    Inverse transformation to convert back to image space
    """
    inverse_transformer = transforms.Compose([
        transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225]
        ),
        transforms.ToPILImage()
    ])
    return inverse_transformer

def tight_crop(image, target_dim=(200, 800), debug=False):
    """
    Perform a tighter crop around the test strip and resize to target dimensions
    
    Args:
        image: Input PIL Image
        target_dim: Target dimensions (height, width) for the output
        debug: Whether to show debug visualizations
    """
    try:
        # Convert PIL Image to numpy array
        image_np = np.array(image)
        
        # Convert to grayscale
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Use Otsu's thresholding
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find non-zero points
        coords = cv2.findNonZero(thresh)
        x, y, w, h = cv2.boundingRect(coords)
        
        # Add minimal padding
        padding_x = int(w * 0.05)
        padding_y = int(h * 0.05)
        
        x = max(0, x - padding_x)
        y = max(0, y - padding_y)
        w = min(image_np.shape[1] - x, w + 2*padding_x)
        h = min(image_np.shape[0] - y, h + 2*padding_y)
        
        # Extract ROI
        roi = image_np[y:y+h, x:x+w]
        
        if debug:
            # Show the threshold image and final crop
            plt.figure(figsize=(15, 5))
            plt.subplot(131)
            plt.imshow(thresh, cmap='gray')
            plt.title('Threshold')
            plt.axis('off')
            
            # Draw rectangle on original
            debug_img = image_np.copy()
            cv2.rectangle(debug_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            plt.subplot(132)
            plt.imshow(cv2.cvtColor(debug_img, cv2.COLOR_BGR2RGB))
            plt.title('Detected Region')
            plt.axis('off')
            
            plt.subplot(133)
            plt.imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
            plt.title('Final Crop')
            plt.axis('off')
            plt.show()
        
        # Convert to PIL Image
        roi_pil = Image.fromarray(roi.astype('uint8'))
        
        # Calculate aspect ratio preserving dimensions
        aspect_ratio = w / h
        target_aspect = target_dim[1] / target_dim[0]
        
        if aspect_ratio > target_aspect:
            # Width is limiting factor
            new_width = target_dim[1]
            new_height = int(new_width / aspect_ratio)
        else:
            # Height is limiting factor
            new_height = target_dim[0]
            new_width = int(new_height * aspect_ratio)
            
        # Resize while maintaining aspect ratio
        roi_pil = roi_pil.resize((new_width, new_height), Image.ANTIALIAS)
        
        # Create new image with target dimensions (white background)
        final_image = Image.new('RGB', (target_dim[1], target_dim[0]), (255, 255, 255))
        
        # Paste resized image in center
        paste_x = (target_dim[1] - new_width) // 2
        paste_y = (target_dim[0] - new_height) // 2
        final_image.paste(roi_pil, (paste_x, paste_y))
        
        if debug:
            plt.figure(figsize=(5, 5))
            plt.imshow(final_image)
            plt.title(f'Resized to {target_dim}')
            plt.axis('off')
            plt.show()
        
        return final_image
    
    except Exception as e:
        if debug:
            print(f"Tight crop failed: {str(e)}")
        return image
