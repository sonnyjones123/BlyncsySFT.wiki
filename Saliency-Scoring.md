## 😫 How to Use Saliency Scoring Functions

This package contains a function that allows you to use your current model to score the ground truths from your training, validation, or testing set based on generated bounding boxes from the saliency map caluclated by running an image through the model. Please follow the steps below if you would like to use these functions. 

These functions will automatically determine which device you have available (CPU or GPU) and use the appropriate device.

```python
# Importing packages
from BlyncsySFT.models import custom_faster_rcnn # This function is not needed if you have a different function to create your model
from BlyncsySFT.saliency import plot_saliency_bbox, score_images, saliency_dataloader
from torchvision import datasets
import torchvision.transforms as T
```

***

### 🦾 Creating Model
For this example, we will use a custom Faster R-CNN model provided by this package. You can use any model you want, but it must be a PyTorch model since this package utilizes the PyTorch gradient functions to calculate the saliency maps. We will use a Faster R-CNN model with 2-class prediction as an example.

```python
# Creating Faster R-CNN Model with 2 output classes from pre-trained model
model = custom_faster_rcnn(num_classes = 2, state_dict_path = "../guardrail-damage/models/guardrail-damage_best.pth")
```

Next, we need to create a dataset to grab the images and targets for our dataset.

```python
# Creating dataset for saliency
dataset = datasets.CocoDetection(root="../guardrail-damage/images/validation", 
                                 annFile="../guardrail-damage/annotation_files/validation_modified.json", 
                                 transform=T.ToTensor())
```

***

### 📈 First Function: plot_saliency_bbox
This function takes the model and an associated image/target combo and outputs plots with the original images with the generated and ground truth bbox plotted, as well as the saliency map that was used to generated the bounding box. 

Optionally, you can choose to save the image by providing a path to save the plot to the function under the variable name: save_path.


```python
# Extracting the image and target from the dataset using an index
image, target = dataset[0]

# Plotting the image, bounding boxes, and saliency map
plot_saliency_bbox(model, image, target, save_path = None)
```

*Output*<br>
![image80791_generate_box](https://github.com/user-attachments/assets/fcad74b6-12b9-4862-8fb4-6e7f066faf21)

***

### 💯 Second Function: score_images
This function takes in a model and a dataloader to score all the images in the dataloader. You can retrieve a dataloader using the helper function called saliency_dataloader() in BlyncsySFT.saliency.

score_images takes in 3 parameters: the model, the dataloader, and an alpha value with a default value of 0.7. The ground truths of the images and scored based on the IoU overlap between the generated and ground truth bounding boxes and the distance between the centers of each box. A higher alpha value puts more weight on IoU overlap for scoring.

```python
# Creating dataloader
data_loader = saliency_dataloader(image_folder ="../guardrail-damage/images/validation", 
                                  annotation_file ="../guardrail-damage/annotation_files/validation_modified.json",
                                 num_workers = 4)
```

```python
# Scoring the images using the model and dataloader
score_list = score_images(model, data_loader, alpha = 0.7)
```


*Output*<br>
```
Processed 1/8682 batches - Elapsed time: 0.77s
Processed 501/8682 batches - Elapsed time: 53.25s
Processed 1001/8682 batches - Elapsed time: 97.18s
Processed 1501/8682 batches - Elapsed time: 141.24s
Processed 2001/8682 batches - Elapsed time: 185.12s
Processed 2501/8682 batches - Elapsed time: 227.84s
Processed 3001/8682 batches - Elapsed time: 272.52s
Processed 3501/8682 batches - Elapsed time: 316.81s
Processed 4001/8682 batches - Elapsed time: 360.67s
Processed 4501/8682 batches - Elapsed time: 404.76s
Processed 5001/8682 batches - Elapsed time: 449.64s
Processed 5501/8682 batches - Elapsed time: 493.22s
Processed 6001/8682 batches - Elapsed time: 536.49s
Processed 6501/8682 batches - Elapsed time: 579.81s
Processed 7001/8682 batches - Elapsed time: 623.10s
Processed 7501/8682 batches - Elapsed time: 666.21s
Processed 8001/8682 batches - Elapsed time: 709.24s
Processed 8501/8682 batches - Elapsed time: 752.86s
```

After scoring your images, you can go back to the visualization function and check out the images that you scored!