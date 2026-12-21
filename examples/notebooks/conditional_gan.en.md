# Train a conditional GAN to draw a requested column

Can a generator follow an instruction? Give it a number from 0 to 7 and ask it to draw a bright vertical stripe in that column. You will build a conditional generative adversarial network (CGAN), score its answers, then adapt the same idea to handwritten digits. The stripe experiment needs Jittor, NumPy and a CPU. Matplotlib displays the images. Only the optional digit experiment needs a dataset download. [Install Jittor](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html)

## Build an image and its condition together

Each training example has two parts. The integer label specifies the column. The image has eight rows, with the chosen column bright in every row. Adding small independent pixel noise gives many valid images for the same instruction. The clean template uses values of −1 and +1, and the noise can take individual pixels slightly beyond those values.

<!-- cell:1 -->

<!-- cell:2 -->

Look for an image batch of shape `(3, 1, 8, 8)` and three labels. Each label must remain an integer because the networks use it to index a learned embedding table.

## Give both networks the instruction

The generator draws a 16-dimensional noise vector for each example. Looking up its label gives another 16 features. Concatenating along the feature axis gives a matrix with 32 columns and preserves one row per example. The last layer predicts 64 pixel values. A tanh brings them into the template's intensity range before the reshape restores the channel and spatial dimensions.

<!-- cell:3 -->

The discriminator sees the proposed image *and* the label. A plausible stripe in column 7 should be a poor answer to a request for column 3. A discriminator that sees only pixels has no way to give the generator feedback about this mistake. Here the discriminator learns its own 64-feature embedding and appends it to the 64 flattened pixels. Its single output per example is a logit.

<!-- cell:4 -->

<!-- cell:5 -->

## Alternate the two updates

Train with binary cross-entropy on logits. For the discriminator, a real image paired with its label has target one and a generated image paired with the requested label has target zero. For the generator, the target for that second pair becomes one. The loss applies the logistic transformation internally, so the discriminator can pass its output straight to the loss.

<!-- cell:6 -->

<!-- cell:7 -->

Each optimizer owns one model's parameters. The first pass cuts the gradient at the generated images with `stop_grad()`. The next pass draws fresh noise and keeps the path through the updated discriminator connected to the generator. Native Jittor's `step(loss)` differentiates the supplied loss and applies the update. The printed losses can move in opposite directions as one opponent catches up with the other.

## Test whether the label controls the pixels

Average the brightness down the rows of each generated image. The resulting eight values score the columns, and the index of the largest gives a predicted label. Test four noise draws for each of the eight instructions so that every class counts equally.

<!-- cell:8 -->

A result of 32/32 would mean all 32 stripes peaked in the requested column. Even a perfect result leaves open whether stripes have the right width, brightness and texture. Compare the real and generated rows using a common grayscale range.

<!-- cell:9 -->

If stripes systematically appear along the wrong axis, check which dimension you averaged. If the label score is high but every image for a given label looks identical, hold the label fixed and vary only the noise. The column test measures conditional accuracy and gives no credit for diversity within one class.

## Repeat the experiment through the PyTorch API

The compatibility example activates Jittor's shim before importing `torch`. It reuses NumPy and the dimensions defined above. The model now defines `forward`, and feature concatenation uses `torch.cat`. [Using the PyTorch API](torch_compat.en.md)

<!-- cell:10 -->

<!-- cell:11 -->

Notice that this sampler builds its background around zero and its stripe around one. Both versions test column selection, but they use different pixel distributions. Use matching template values if you want to compare textures or loss curves across the two versions.

<!-- cell:12 -->

The explicit update uses `zero_grad()`, `backward()` and `step()`. Follow the two calls to the generator and locate the one whose output is detached. The same brightest-column measurement works on either implementation.

<!-- cell:13 -->

## Move from stripes to digits

The optional cell downloads MNIST when needed and updates both networks on three batches. It converts RGB input to one grayscale channel so that concatenating the label channel gives the two channels the discriminator expects. It resizes images to 32 by 32 and maps their intensities to the generator's tanh range. The generator seeds an 8 by 8 feature map with noise and a digit embedding. The discriminator reshapes its own embedding into an image-sized condition channel and reads the two channels together. Convert byte labels to int32 indices before the embedding lookup so they are not interpreted as a mask. Three updates test the training loop, not image quality. Remove the early break for a full epoch.

<!-- cell:14 -->

For a shorter experiment, keep the stripe data and switch to a least-squares GAN. Minimize squared error from scores of one for real pairs and zero for generated pairs in the discriminator update. In the generator update minimize squared error from one. Repeat the column test and inspect the images with the same grayscale limits. To explore convolutional architectures on a small offline dataset, continue with [DCGAN](dcgan.en.md).
