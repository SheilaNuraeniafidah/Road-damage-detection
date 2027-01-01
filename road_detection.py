#import library
import os
import yaml
from ultralytics import YOLO
import torch
import matplotlib.pyplot as plt
from IPython.display import display, Image

# Check GPU
if torch.cuda.is_available():
    print("GPU is available")
else:
    print("GPU is not available, using CPU")

#path configuration 
data_yaml = "dataset/data.yaml"
model = YOLO('yolov8n.pt')
epoch = 30
batch_size = 8
image_size = 416
device = 'cuda' if torch.cuda.is_available() else 'cpu'

#read and show dataset configuration
with open(data_yaml, 'r') as file:
    data_config = yaml.safe_load(file)

print("Dataset configuration:")
print(f"number of classes :  {data_config['nc']}")
print(f"class names :  {data_config['names']}")
print(f"train path :  {data_config['train']}")    
print(f"validation path :  {data_config['val']}")
print(f"test path :  {data_config['test']}")

#verified folder structure
folders_check = [
    data_config['train'].replace('/images', ''),
    data_config['val'].replace('/images', ''),
    data_config['test'].replace('/images', '')
]
for folder in folders_check:
    images_path = os.path.join(folder, 'images')
    labels_path = os.path.join(folder, 'labels')

    if os.path.exists(images_path) and os.path.exists(labels_path):
        img_count = len([f for f in os.listdir(images_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        label_count = len([f for f in os.listdir(labels_path) if f.endswith('.txt')])
        print(f"✓ {folder}: {img_count} images, {label_count} labels")
    else:
        print(f"✗ {folder}: Missing images or labels folder")


print(f"Model architecture: {model}")

#train configuration
train_config = {
    'data': data_yaml,      
    'epochs': epoch,           
    'batch': batch_size,        
    'imgsz': image_size,        # Resolution
    'device': device,           # using gpu
    'workers': 0,               # for data loading
    'patience': 10,             # Early stopping
    'save': True,               # save model
    'project': 'runs/detect',   
    'name': 'road_damage_indonesia',  
    'exist_ok': True,           # Overwrite if folder exist
    'verbose': True,            # log detail
    'seed': 42,                 # Seed for reproductivity
    'amp': True,                # Mixed precision for fast training
    'val': True,                # Validation 
}

print("training configuration")
for key, value in train_config.items():
    print(f" {key} : {value}")

#train the model
print("starting training...")

try:
    results = model.train(**train_config)
    print("Training completed successfully!")
    print(f"Best model saved at: {results.save_dir}")
    
except Exception as e:
    print(f"Training failed with error: {e}")
    raise

#show training result
print("\nTraining results:")

#path training result
results_path = "runs/detect/road_damage_indonesia"

#show graph
plots_to_show = ['results.png', 'confusion_matrix.png', 'F1_curve.png', 'PR_curve.png']

for plot in plots_to_show:
    plot_path = os.path.join(results_path, plot)
    if os.path.exists(plot_path):
        print(f"\nDisplaying {plot}:")
        display(Image(plot_path))

#validate the model
print("\nValidating model...")

#load best model 
best_model_path = os.path.join(results_path, 'weights', 'best.pt')
if os.path.exists(best_model_path):
    best_model = YOLO(best_model_path)

    val_results = best_model.val(data=data_yaml, split='val')
    
    print(f"Validation mAP50: {val_results.box.map50:.4f}")
    print(f"Validation mAP50-95: {val_results.box.map:.4f}")
    
    # show metrics - fixed version
    print("\nPer-class metrics:")
    
    # Check if per-class metrics are available
    try:
        # Get per-class metrics safely
        class_names = data_config['names']
        num_classes = len(class_names)
        
        # Check if we have per-class arrays
        if hasattr(val_results.box, 'mp') and hasattr(val_results.box.mp, '__len__'):
            precision_per_class = val_results.box.mp
        else:
            precision_per_class = None
            
        if hasattr(val_results.box, 'mr') and hasattr(val_results.box.mr, '__len__'):
            recall_per_class = val_results.box.mr
        else:
            recall_per_class = None
            
        if hasattr(val_results.box, 'map50') and hasattr(val_results.box.map50, '__len__'):
            map50_per_class = val_results.box.map50
        else:
            map50_per_class = None
            
        if hasattr(val_results.box, 'map') and hasattr(val_results.box.map, '__len__'):
            map_per_class = val_results.box.map
        else:
            map_per_class = None
        
        # Display per-class metrics if available
        if (precision_per_class is not None and recall_per_class is not None and 
            map50_per_class is not None and map_per_class is not None):
            
            for i, class_name in enumerate(class_names):
                if i < len(precision_per_class):
                    print(f"  {class_name}:")
                    print(f"    Precision: {precision_per_class[i]:.4f}")
                    print(f"    Recall: {recall_per_class[i]:.4f}")
                    print(f"    mAP50: {map50_per_class[i]:.4f}")
                    print(f"    mAP50-95: {map_per_class[i]:.4f}")
        else:
            print("  Per-class metrics not available as arrays")
            print("  Overall metrics:")
            print(f"    Overall Precision: {val_results.box.mp:.4f}")
            print(f"    Overall Recall: {val_results.box.mr:.4f}")
            print(f"    Overall mAP50: {val_results.box.map50:.4f}")
            print(f"    Overall mAP50-95: {val_results.box.map:.4f}")
            
    except Exception as e:
        print(f"Error displaying per-class metrics: {e}")
        print("Overall metrics:")
        print(f"  mAP50: {val_results.box.map50:.4f}")
        print(f"  mAP50-95: {val_results.box.map:.4f}")
        
else:
    print("Best model not found!")

# save training info
training_info = {
    'model_size': str(model),
    'epochs': epoch,
    'batch_size': batch_size,
    'image_size': image_size,
    'dataset_classes': data_config['names'],
    'num_classes': data_config['nc'],
    'best_model_path': best_model_path if os.path.exists(best_model_path) else None,
    'training_complete': True
}

# Create results directory if it doesn't exist
os.makedirs(results_path, exist_ok=True)

with open(os.path.join(results_path, 'training_info.yaml'), 'w') as f:
    yaml.dump(training_info, f)

print(f"\nTraining info saved to: {os.path.join(results_path, 'training_info.yaml')}")
print("Training notebook completed successfully!")