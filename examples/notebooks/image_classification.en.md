# Train a classifier on your own images

How can you tell which file reached the model and whether it has the right label? Write 12 PNG files to disk, read back one pixel, then train, evaluate and classify a single image. The entire lesson runs on a CPU without downloading a dataset.

Start with [your first training run](getting_started.en.md) if training loops are new to you. Each image has a single color, so you can check the model’s decision by inspecting the red and blue channels.

## Separate splits first, then classes

Each path has three parts. For example, `train/blue/0.png` is a training image of class `blue`. Different intensities keep the validation images distinct. The files also have different widths and heights, which we will handle before batching.

<!-- cell:1 -->

For your own files, skip the color generation loop and set `root` to the directory containing `train` and `val`. Put images directly inside their class directories. Keep adjacent video frames or photos of the same subject in the same split. Otherwise, validation can overestimate performance on new subjects.

## Check preprocessing with a single pixel

`ImageFolder` sorts directory names before assigning class indices. Although we created `red` first, `blue` comes first alphabetically. Each split builds its own mapping. A missing class can change the meaning of an index, so compare the mappings before inspecting the first sample.

The transforms run in order. `Resize((8, 12))` specifies height 8 and width 12. `ToTensor` converts a PIL RGB image to a channels-first FP32 array and divides by 255. Subtracting 0.5 and dividing by 0.5 in every channel gives `p / 127.5 - 1` for an original pixel value `p`.

<!-- cell:2 -->

Expect approximately `[-0.843, -0.765, 0.294]`. If blue comes first, check the channel order of your image reader. If all values are near −1, check for a second division by 255. For a pretrained model, use the original input size, means and standard deviations.

## Inspect the final batch

An individual sample is a `(C, H, W)` NumPy array. During iteration Jittor stacks samples into a tensor of shape `(N, C, H, W)`. Use a validation batch size of three and find the fourth image.

<!-- cell:3 -->

The label batches are `[0, 0, 1]` and `[1]`. The last batch retains its batch axis. Dropping it would leave half the red images out of the evaluation.

## Learn a decision from the mean color

Averaging over height and width gives three values per image. A linear layer produces one score per class. Cross entropy takes these scores and integer labels directly. Two batches per epoch over eight epochs give 16 updates.

<!-- cell:4 -->

Averaging discards all spatial information. For objects of similar color but different shapes, keep the loading pipeline and try a [residual network](resnet_training.en.md) to learn local features.

## Count correct predictions across images

`eval()` changes the model’s mode. `no_grad()` disables gradient recording during evaluation. Sum correct predictions and image counts separately, then divide once. If the first batch were entirely right and the second entirely wrong, the correct result would be 3/4. Averaging batch accuracies would give 1/2.

<!-- cell:5 -->

Expect `4/4 = 100%` for these four color patches. With real files, adjust the class mapping, sample counts and pixel checks first, then measure performance on an independent validation set.

## Run inference on one file

Convert the file to RGB and reuse validation preprocessing. `x[None, ...]` restores a batch axis of length one. The highest-scoring column refers to the training class list. Save that list along with the weights for deployment.

<!-- cell:6 -->

The expected output is `red`. The final line removes the temporary directory created by the lesson. Try a blue file and adjust the assertion. Then add a random transform to training only and repeat inference on the same validation file.
