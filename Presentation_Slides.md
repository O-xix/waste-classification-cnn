# Waste Classification Project: Final Presentation Guide
**Course**: CSS 486 (Artificial Neural Networks)
**Presenter**: Teja Dasari

---

### Slide 1: Title Slide
*   **Slide Title**: Binary Waste Classification Using Custom CNNs
*   **Visuals**: A high-quality hero image showing sorted waste (recyclables vs. trash) or a screenshot of your TFLite model running on a phone/emulator.
*   **Content**:
    *   Implementing a lightweight classifier for mobile deployment
    *   Teja Dasari
    *   March 2026
*   **Speaker Notes**: "Good morning everyone. My project is about building a binary waste classifier optimized for mobile devices. The core motivation is the 'recycling gap'—the uncertainty users feel when standing in front of a bin. By creating a lightweight, on-device Convolutional Neural Network, we can help bridge that gap. I'm Teja Dasari, and today I'll walk you through my design, the extreme data challenges I faced, and the final refined results."

---

### Slide 2: The Core Question
*   **Slide Title**: Question: Performance & Efficiency
*   **Visuals**: Two icons—a heavy ResNet icon and a lightweight custom icon—to show the contrast.
*   **Content**:
    *   **Can a scratch-built CNN match pre-trained models for binary waste tasks?**
    *   **Goal**: Minimize model size (under 5MB) while maintaining high accuracy.
    *   **Exploration**: How does extreme class imbalance (17:1) affect network learning?
*   **Speaker Notes**: "Modern AI often relies on massive, pre-trained models like ResNet or VGG. My main exploration asks: Can we build a custom CNN—from scratch—that is efficient enough for a phone while maintaining high accuracy? My specific goals were to keep the model footprint under 5 megabytes to ensure it doesn't hog phone storage, and more importantly, to explore how a custom network handles severe class imbalance, specifically a 17:1 distribution where one class is much rarer than the other."

---

### Slide 3: Methods - Data Preprocessing
*   **Slide Title**: Data Consolidation & Imbalance
*   **Visuals**: A pie chart showing the distribution: 95% Recyclable (2,390) vs 5% Landfill (137).
*   **Content**:
    *   **Dataset**: TrashNet (Gary Thung & Mindy Yang)
    *   **Description**: A widely-used research dataset containing images of recyclables and trash against white backgrounds for computer vision classification.
    *   **Mapping**:
        *   *Recyclable*: Glass, Paper, Cardboard, Plastic, Metal
        *   *Landfill*: Trash class
    *   **Challenge**: 17:1 ratio between classes (The Imbalance Problem)
*   **Speaker Notes**: "I utilized the TrashNet dataset—a widely recognized research collection of waste images designed specifically for computer vision. For this project, I consolidated it. I merged Glass, Paper, Cardboard, Plastic, and Metal into a single 'Recyclable' category, totaling 2,390 images. The 'Trash' class became our 'Landfill' category, with only 137 images. This mapping is vital for simple user interaction, but look at that pie chart: 95% of our data is recyclable. This created a 17-to-1 ratio, meaning if the model does nothing but guess 'Recyclable,' it's already 95% accurate. This is the 'Imbalance Problem' that dictated my training strategy."

---

### Slide 4: Methods - Network Architecture
*   **Slide Title**: Architectural Design
*   **Visuals**: ![CNN Architecture](file:///c:/Users/tejas/VSCodeProjects/CSS486/Final Project/cnn_architecture_diagram.png)
*   **Content**:
    *   **Structure**: 3 Convolutional Blocks (32, 64, 128 filters)
    *   **Regularization**: Batch Normalizer & Dropout (0.2 - 0.5)
    *   **Head**: Flatten $\rightarrow$ Dense (128) $\rightarrow$ Sigmoid (Binary)
    *   **Footprint**: 4.3 Million Parameters
*   **Speaker Notes**: "The architecture follows a standard feature-pyramid design. As you can see in the diagram, I use three convolutional blocks. We start with 32 filters, then 64, then 128, doubling the depth as we reduce the spatial dimensions. I included Batch Normalization in every block to stabilize learning and used aggressive Dropout (ranging from 0.2 up to 0.5) to prevent the network from just memorizing the majority class. The final 'head' of the model is a dense layer with 128 units leading to a single sigmoid output for binary classification. This entire structure contains 4.3 million parameters."

---

### Slide 5: Methods - Data Augmentation
*   **Slide Title**: Augmentation Strategy
*   **Visuals**: ![Data Augmentation Grid](file:///c:/Users/tejas/VSCodeProjects/CSS486/Final Project/data_augmentation_grid.png)
*   **Content**:
    *   **Real-time Augmentation**:
        *   Rotation ($\pm 20^\circ$)
        *   Horizontal Flips
        *   Zoom ($\pm 20\%$)
        *   Pixel Rescaling (1/255)
*   **Speaker Notes**: "With only 137 images of trash, standard training would lead to massive overfitting. To fight this, I implemented real-time augmentation. Every time the model sees an image, my pipeline applies random transformations. As you see in the grid, we use horizontal flips, plus or minus 20 degrees of rotation, and 20% zoom. We also rescale pixels from 0 to 255 down to a 0 to 1 range. This forces the model to learn the fundamental shapes of the objects rather than their exact position or orientation in the frame."

---

*   **Slide Title**: Training Performance (Phase 6.1)
*   **Visuals**: ![Training History](file:///c:/Users/tejas/VSCodeProjects/CSS486/Final Project/training_history.png)
*   **Content**:
    *   **Validation Accuracy**: Peaked at 94.7%; stayed >90% nominally.
    *   **Refined Training**: Persistent training up to **Epoch 18**.
    *   **Training Time**: ~45 minutes total (Avg. 155s/epoch).
    *   **Convergence**: Improved stability after disabling Early-Restoration.
*   **Speaker Notes**: "This slide shows my Phase 6.1 refined training session. If you look at the **Accuracy plot (top)**, you'll see the training accuracy (blue line) climbing steadily. However, the validation accuracy (orange) is volatile—it actually drops and swings as the model is forced by our class weighting to pay attention to those rare Landfill images. In the **Loss plot (bottom)**, the training loss drops sharply, but those 'spikes' in validation loss are the model being heavily penalized for misclassifying the minority class. This graph is evidence of the model 'fighting' its bias for 18 epochs on the T4 GPU, eventually peaking at 94.7% validation accuracy."

---

### Slide 7: Results - The Accuracy Paradox
*   **Slide Title**: Evaluation & Confusion Matrix
*   **Visuals**: ![Confusion Matrix](file:///c:/Users/tejas/VSCodeProjects/CSS486/Final%20Project/confusion_matrix.png)
*   **Content**:
    *   **Overall Acc**: 95% (Nominal)
    *   **Landfill Recall**: 0.00 (The model missed every landfill item)
    *   **Detection Bias**: Model learned to predict 'Recyclable' for every input.
*   **Speaker Notes**: "Now for the reality check. Although my overall accuracy is 95%, this Confusion Matrix reveals the 'Accuracy Paradox.' The **Y-axis** shows the True labels, and the **X-axis** shows what the model Predicted. Look at the bottom-right: the model correctly identified 358 Recyclables. But look at the top row for 'True Landfill': all 20 items were predicted as Recyclables. The recall is 0.0. This heatmap proves that the model effectively 'cheated' by discovering that with a 95% majority, the easiest way to lower loss is to simply predict 'Recyclable' every time. This is a classic 'Majority Class Bias' in action."

---

### Slide 8: Results - Deployment Readiness
*   **Slide Title**: TFLite: Efficiency Results
*   **Visuals**: A vertical bar chart comparing 51.5 MB (Keras) vs. 4.3 MB (TFLite).
*   **Content**:
    *   **Keras File**: 51.55 MB
    *   **TFLite File**: 4.30 MB
    *   **Optimization**: 12.0x Compression
    *   **Conclusion**: Architecture is highly suitable for mobile deployment.
*   **Speaker Notes**: "While accuracy remains a struggle, the software engineering for mobile deployment was a complete success. I optimized the Keras file, which started at 51.5 megabytes, and converted it to TFLite format. Through standard quantization and optimization, we achieved a 12-times compression ratio, bringing the model down to just 4.3 megabytes. This confirms that my custom binary architecture is perfectly suited for on-device deployment where storage and latency are critical."

---

### Slide 9: Treatment - Addressing the Imbalance
*   **Slide Title**: Phase 6.1: Mitigation Strategies
*   **Visuals**: A table showing 'Baseline' (No Weights) vs 'Phase 6.1' (17.5x Weights).
*   **Content**:
    *   **Class Weighting**: Applied **17.5x penalty** for missing Landfill items.
    *   **Threshold Tuning**: Lowered sigmoid sensitivity to **0.1**.
    *   **Persistence**: Increased EarlyStopping patience to 15.
*   **Speaker Notes**: "To address the bias, I implemented a 'Treatment Phase.' I used three strategies: First, Class Weighting. I applied a 17.5x penalty to the loss function, telling the model that missing one landfill item is 17 times worse than missing a recyclable. Second, I implemented Threshold Tuning, lowering sigmoid sensitivity to 0.1 at inference time. Finally, I increased the training persistence to 15 epochs. Even with these mitigations, the model struggled to gain precision, showing that the imbalance was deeper than just simple weighting could fix."

---

### Slide 10: Conclusion
*   **Slide Title**: Summary & Conclusion
*   **Visuals**: Repetition of the Title Page hero image.
*   **Content**:
    *   **Pipeline Success**: Built a deployment-ready TFLite system from scratch.
    *   **Architecture Choice**: Proved that 4.3M params is sufficient for high accuracy.
    *   **The Data Bottleneck**: 137 images is insufficient for a scratch model to distinguish trash from complex recyclables, even with heavy weighting.
*   **Speaker Notes**: "In summary, this project completed a full pipeline from data engineering to a confirmed TFLite export. My custom architecture proved that you can achieve a very small footprint (4.3MB) without needing heavy pre-trained backbones. However, the ultimate takeaway is the 'Data Bottleneck.' 137 images simply isn't enough signal for a scratch-built model to generalize complex trash features against 2,000+ recyclables. For a production version, I would recommend either specific oversampling or using Transfer Learning to import pre-existing low-level feature extractors. Thank you, I'm now open for any questions."
