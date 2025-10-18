#This code is the simplest example of image compression based on neural networks
#Comparison with JPEG is provided as well
#It is a demonstation for Information Theory course
#Written by Evgeny Belyaev, July 2024.
import os
import math
import numpy
from matplotlib import pyplot as plt
from PIL import Image
import imghdr
import tensorflow
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Model
#from keras import backend as K
import tensorflow.keras.backend as K

from skimage.metrics import structural_similarity as ssim


import tensorflow as tf

print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

class CodebookStatsCallback(tf.keras.callbacks.Callback):
    def __init__(self, codebook_size, train_data, sample_size=256, vq_layer_name="vector_quantizer"):
        super().__init__()
        self.codebook_size = codebook_size
        self.train_data = train_data
        self.sample_size = sample_size
        self.vq_layer_name = vq_layer_name

    def on_train_begin(self, logs=None):
        vq_input = self.model.get_layer(self.vq_layer_name).input
        self.pre_vq_model = tf.keras.Model(self.model.input, vq_input)
        self.vq_layer = self.model.get_layer(self.vq_layer_name)

    def on_epoch_end(self, epoch, logs=None):
        n = self.train_data.shape[0]
        k = min(self.sample_size, n)
        idx = numpy.random.choice(n, k, replace=False)
        batch = self.train_data[idx]

        z_e = self.pre_vq_model(batch)
        _, indices = self.vq_layer(z_e)
        indices = tf.cast(indices, tf.int32).numpy().reshape(-1)

        unique, counts = numpy.unique(indices, return_counts=True)
        live = unique.size
        dead = self.codebook_size - live

        probs = numpy.zeros(self.codebook_size, dtype=numpy.float64)
        probs[unique] = counts / indices.size
        eps = 1e-12
        p = probs + eps
        p /= p.sum()
        perplexity = numpy.exp(-numpy.sum(p * numpy.log(p)))

        print(f"Epoch {epoch+1}: live_codes={live}/{self.codebook_size}, dead_codes={dead}, perplexity={perplexity:.2f}")


from EntropyCodec import *

#source folder with test images
testfolder = './test/'
#source folder with train images
trainfolder = './train/'
#size of test and train images
w=128
h=128
#If 0, then the training will be started, otherwise the model will be readed from a file
LoadModel = 0

bt = 2
epochs = 2000

batch_sizeM1 = 16
n1M1=128
n2M1=32
n3M1=16

codebook_size = 256
vq_beta = 0.40
num_codebooks = 4

NumImagesToShow = 5

b = 2

def PSNR_RGB(image1,image2):
    width, height = image1.size
    I1 = numpy.array(image1.getdata()).reshape(image1.size[0], image1.size[1], 3)
    I2 = numpy.array(image2.getdata()).reshape(image2.size[0], image2.size[1], 3)
    I1 = numpy.reshape(I1, width * height * 3)
    I2 = numpy.reshape(I2, width * height * 3)
    I1 = I1.astype(float)
    I2 = I2.astype(float)
    mse = numpy.mean((I1 - I2) ** 2)
    if (mse == 0):  
        psnr=100.0
    else:
        max_pixel = 255.0
        psnr = 20 * math.log10(max_pixel / math.sqrt(mse))
    return psnr

def PSNR(y_true, y_pred):
    max_pixel = 1.0
    return 10.0 * (1.0 / math.log(10)) * K.log((max_pixel ** 2) / (K.mean(K.square(y_pred - y_true))))

def msssim_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    ms = tf.image.ssim_multiscale(
        y_true, y_pred,
        max_val=1.0,
        power_factors=(0.0448, 0.2856, 0.3001),
        filter_size=7
    )
    return 1.0 - tf.reduce_mean(ms)

def reconstruction_loss(y_true, y_pred):
    eps = 1e-3
    charbonnier = tf.reduce_mean(tf.sqrt(tf.square(y_true - y_pred) + eps * eps))
    def edge_mag(x):
        e = tf.image.sobel_edges(x)
        gx = e[..., 0]
        gy = e[..., 1]
        return tf.sqrt(gx * gx + gy * gy + 1e-6)
    eloss = tf.reduce_mean(tf.abs(edge_mag(y_true) - edge_mag(y_pred)))
    msssim = msssim_loss(y_true, y_pred)
    return 0.6 * charbonnier + 0.2 * msssim + 0.2 * eloss

def LoadImagesFromFolder (foldername):
    dir_list = os.listdir(foldername)
    N = 0
    Nmax = 0
    for name in dir_list:
        fullname = foldername + name
        filetype = imghdr.what(fullname)
        if filetype is None:
            print('')
        else:
            Nmax = Nmax + 1

    x = numpy.zeros([Nmax, w, h, 3])
    N = 0
    for name in dir_list:
        fullname = foldername + name
        filetype = imghdr.what(fullname)
        if filetype is None:
            print('Unknown image format for file: ', name)
        else:
            print('Progress: N = %i' % N)
            image = Image.open(fullname)
            I1 = numpy.array(image.getdata()).reshape(image.size[0], image.size[1], 3)
            x[N, :, :, :] = I1
            N = N + 1
    return x



class VectorQuantizerEMA(layers.Layer):
    def __init__(self, num_embeddings, embedding_dim, decay=0.99, epsilon=1e-5, beta=0.25, revive_threshold=1.0, **kwargs):
        super().__init__(**kwargs)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.decay = decay
        self.epsilon = epsilon
        self.beta = beta
        self.revive_threshold = revive_threshold

    def build(self, input_shape):
        self.embeddings = self.add_weight(
            name="embeddings",
            shape=(self.num_embeddings, self.embedding_dim),
            initializer=keras.initializers.VarianceScaling(scale=1.0, mode="fan_avg", distribution="uniform"),
            trainable=False
        )
        self.ema_cluster_size = self.add_weight(
            name="ema_cluster_size",
            shape=(self.num_embeddings,),
            initializer="zeros",
            trainable=False
        )
        self.ema_dw = self.add_weight(
            name="ema_dw",
            shape=(self.num_embeddings, self.embedding_dim),
            initializer="zeros",
            trainable=False
        )

    def call(self, z_e, training=None):
        z_shape = tf.shape(z_e)
        flat_z = tf.reshape(z_e, [-1, self.embedding_dim])

        distances = (
            tf.reduce_sum(flat_z**2, axis=1, keepdims=True)
            - 2.0 * tf.matmul(flat_z, self.embeddings, transpose_b=True)
            + tf.reduce_sum(self.embeddings**2, axis=1)
        )
        encoding_indices = tf.argmin(distances, axis=1)
        encodings = tf.one_hot(encoding_indices, self.num_embeddings, dtype=z_e.dtype)

        quantized_flat = tf.matmul(encodings, self.embeddings)
        z_q = tf.reshape(quantized_flat, z_shape)

        if training:
            updated_ema_cluster_size = self.ema_cluster_size * self.decay + (1.0 - self.decay) * tf.reduce_sum(encodings, axis=0)
            dw = tf.matmul(encodings, flat_z, transpose_a=True)
            updated_ema_dw = self.ema_dw * self.decay + (1.0 - self.decay) * dw

            n = tf.reduce_sum(updated_ema_cluster_size)
            updated_ema_cluster_size = ((updated_ema_cluster_size + self.epsilon) /
                                        (n + tf.cast(self.num_embeddings, updated_ema_cluster_size.dtype) * self.epsilon)) * n

            new_embeddings = updated_ema_dw / tf.reshape(updated_ema_cluster_size, [-1, 1])

            dead_idx = tf.where(updated_ema_cluster_size < self.revive_threshold)
            num_dead = tf.shape(dead_idx)[0]

            def revive():
                batch_size = tf.shape(flat_z)[0]
                all_idx = tf.math.mod(tf.range(self.num_embeddings), batch_size)
                repl_all = tf.gather(flat_z, all_idx)
                dead_ids = tf.squeeze(dead_idx, axis=1)
                repl = tf.gather(repl_all, dead_ids)

                new_embs = tf.tensor_scatter_nd_update(new_embeddings, dead_idx, repl)
                ones = tf.ones([num_dead], dtype=updated_ema_cluster_size.dtype)
                new_cs = tf.tensor_scatter_nd_update(updated_ema_cluster_size, dead_idx, ones)
                new_dw = tf.tensor_scatter_nd_update(updated_ema_dw, dead_idx, repl)
                return new_embs, new_cs, new_dw

            new_embeddings, updated_ema_cluster_size, updated_ema_dw = tf.cond(
                tf.greater(num_dead, 0),
                revive,
                lambda: (new_embeddings, updated_ema_cluster_size, updated_ema_dw)
            )

            self.ema_cluster_size.assign(updated_ema_cluster_size)
            self.ema_dw.assign(updated_ema_dw)
            self.embeddings.assign(new_embeddings)

        z_q_st = z_e + tf.stop_gradient(z_q - z_e)
        commitment_loss = self.beta * tf.reduce_mean(tf.square(z_e - tf.stop_gradient(z_q)))
        self.add_loss(commitment_loss)

        indices_map = tf.reshape(encoding_indices, z_shape[:-1])
        z_q_st.set_shape(z_e.shape)
        indices_map.set_shape(z_e.shape[:-1])

        return z_q_st, indices_map

    def decode_from_indices(self, indices):
        indices = tf.cast(indices, tf.int32)
        flat_idx = tf.reshape(indices, [-1])
        gathered = tf.gather(self.embeddings, flat_idx)
        out_shape = tf.concat([tf.shape(indices), [self.embedding_dim]], axis=0)
        z_q = tf.reshape(gathered, out_shape)
        return z_q


class MultiVectorQuantizerEMA(layers.Layer):
    def __init__(self, num_codebooks, num_embeddings, embedding_dim, decay=0.99, epsilon=1e-5, beta=0.25, revive_threshold=1.0, **kwargs):
        super().__init__(**kwargs)
        self.num_codebooks = num_codebooks
        self.vqs = [
            VectorQuantizerEMA(
                num_embeddings=num_embeddings,
                embedding_dim=embedding_dim,
                decay=decay,
                epsilon=epsilon,
                beta=beta,
                revive_threshold=revive_threshold,
                name=f"vq_{i}"
            )
            for i in range(num_codebooks)
        ]

    def call(self, z_e, training=None):
        residual = z_e
        z_q_sum = tf.zeros_like(z_e)
        idx_list = []
        for vq in self.vqs:
            z_q_i, idx_i = vq(residual, training=training)
            z_q_sum = z_q_sum + z_q_i
            residual = residual - z_q_i
            idx_list.append(idx_i)
        indices = tf.stack(idx_list, axis=1)
        z_q_sum.set_shape(z_e.shape)
        indices.set_shape((None, self.num_codebooks, z_e.shape[1], z_e.shape[2]))
        return z_q_sum, indices

    def decode_from_indices(self, indices):
        idx = tf.convert_to_tensor(indices, dtype=tf.int32)
        if len(idx.shape) == 3:
            idx = idx[tf.newaxis, ...]
        B = tf.shape(idx)[0]
        K = idx.shape[1]
        z_q_sum = 0
        for i in range(K):
            z_q_i = self.vqs[i].decode_from_indices(idx[:, i, :, :])
            z_q_sum = z_q_sum + z_q_i if i > 0 else z_q_i
        return z_q_sum
    

def ImageCodecModel(trainfolder):
    input = layers.Input(shape=(w, h, 3))
    e1 = layers.Conv2D(n1M1, (7, 7), strides=2, activation="swish", padding="same")(input)
    e2 = layers.Conv2D(n2M1, (5, 5), strides=2, activation="swish", padding="same")(e1)
    e3 = layers.Conv2D(n3M1, (3, 3), strides=2, activation="swish", padding="same")(e2)
    e3 = layers.Conv2D(n3M1, (1, 1), activation=None, name="pre_vq_conv")(e3)
    e3 = layers.LayerNormalization(name="pre_vq_norm")(e3)

    vq_layer = MultiVectorQuantizerEMA(num_codebooks, codebook_size, n3M1, beta=vq_beta, decay=0.99, revive_threshold=1.0, name="vector_quantizer")
    z_q, indices = vq_layer(e3)

    encoder = Model(input, e3, name="encoder")

    decoder_in = layers.Input(shape=(16,16,n3M1))
    x = layers.Conv2DTranspose(n3M1, (3, 3), strides=2, activation="relu", padding="same")(decoder_in)
    x = layers.Conv2DTranspose(n2M1, (5, 5), strides=2, activation="relu", padding="same")(x)
    x = layers.Conv2DTranspose(n1M1, (7, 7), strides=2, activation="relu", padding="same")(x)
    x = layers.Conv2D(3, (3, 3), activation="sigmoid", padding="same")(x)
    decoder = Model(decoder_in, x, name="decoder")

    decoded = decoder(z_q)  
    autoencoder = Model(input, decoded, name="vq_vae")
    autoencoder.compile(optimizer=keras.optimizers.Adam(3e-4), loss=reconstruction_loss, jit_compile=False)
    autoencoder.summary()

    if LoadModel == 0:
        print("Num GPUs Available: ", len(tensorflow.config.list_physical_devices('GPU')))
        xtrain = LoadImagesFromFolder(trainfolder)
        xtrain = xtrain / 255.0

        if tf.config.list_physical_devices('GPU'):
            print("Training on GPU...")
        else:
            print("Training on CPU...")

        codebook_stats_cb = CodebookStatsCallback(
            codebook_size=codebook_size,
            train_data=xtrain,
            sample_size=min(512, len(xtrain)) 
        )

        autoencoder.fit(
            xtrain, xtrain,
            epochs=epochs,
            batch_size=batch_sizeM1,
            shuffle=True,
            callbacks=[codebook_stats_cb]
        )

        encoder.save('encoder_vq.keras', include_optimizer=False)
        decoder.save('decoder_vq.keras', include_optimizer=False)
        autoencoder.save('autoencoder_vq.keras', include_optimizer=False)
    else:
        encoder = keras.models.load_model('encoder_vq.keras', safe_mode=False)
        decoder = keras.models.load_model('decoder_vq.keras', safe_mode=False)
        autoencoder = keras.models.load_model(
            'autoencoder_vq.keras',
            custom_objects={'VectorQuantizerEMA': VectorQuantizerEMA, 'MultiVectorQuantizerEMA': MultiVectorQuantizerEMA},
            safe_mode=False
        )
        vq_layer = autoencoder.get_layer('vector_quantizer')

    return encoder, decoder, vq_layer


def EntropyEncoder (filename,enclayers,size_z,size_h,size_w):
    temp = numpy.zeros((size_z, size_h, size_w), numpy.uint8, 'C')
    for z in range(size_z):
        for h in range(size_h):
            for w in range(size_w):
                temp[z][h][w] = enclayers[z][h][w]
    maxbinsize = (size_h * size_w * size_z)
    bitstream = numpy.zeros(maxbinsize, numpy.uint8, 'C')
    StreamSize = numpy.zeros(1, numpy.int32, 'C')
    HiddenLayersEncoder(temp, size_w, size_h, size_z, bitstream, StreamSize)
    name = filename
    path = './'
    fp = open(os.path.join(path, name), 'wb')
    out = bitstream[0:StreamSize[0]]
    out.astype('uint8').tofile(fp)
    fp.close()

def EntropyDecoder (filename,size_z,size_h,size_w):
    fp = open(filename, 'rb')
    bitstream = fp.read()
    fp.close()
    bitstream = numpy.frombuffer(bitstream, dtype=numpy.uint8)
    declayers = numpy.zeros((size_z, size_h, size_w), numpy.uint8, 'C')
    FrameOffset = numpy.zeros(1, numpy.int32, 'C')
    FrameOffset[0] = 0
    HiddenLayersDecoder(declayers, size_w, size_h, size_z, bitstream, FrameOffset)
    return declayers

def JPEGRDSingleImage(X,TargetBPP,i):
    X = X*255
    image = Image.fromarray(X.astype('uint8'), 'RGB')
    width, height = image. size
    realbpp = 0
    realpsnr = 0
    realQ = 0
    for Q in range(101):
        image.save('test.jpeg', "JPEG", quality=Q)
        image_dec = Image.open('test.jpeg')
        bytesize = os.path.getsize('test.jpeg')
        bpp = bytesize*8/(width*height)
        psnr = PSNR_RGB(image, image_dec)
        if abs(realbpp-TargetBPP)>abs(bpp-TargetBPP):
            realbpp=bpp
            realpsnr=psnr
            realQ = Q
    image.save('test.jpeg', "JPEG", quality=realQ)
    image_dec = Image.open('test.jpeg')
    I1 = numpy.array(image.getdata()).reshape(image.size[0], image.size[1], 3)
    I2 = numpy.array(image_dec.getdata()).reshape(image_dec.size[0], image_dec.size[1], 3)

    psnr = ssim(I1[ :, :, 0], I2[ :, :, 0],data_range=255.0)
    psnr = psnr + ssim(I1[ :, :, 1], I2[ :, :, 1],data_range=255.0)
    psnr = psnr + ssim(I1[ :, :, 2], I2[ :, :, 2],data_range=255.0)
    realpsnr=psnr/3.0
    JPEGfilename = 'image%i.jpeg' % i
    image.save(JPEGfilename, "JPEG", quality=realQ)
    return realQ, realbpp, realpsnr


def compute_perplexity(indices, codebook_size):
    indices_flat = indices.flatten()
    unique_indices, counts = numpy.unique(indices_flat, return_counts=True)
    probs = numpy.zeros(codebook_size)
    probs[unique_indices] = counts / len(indices_flat)
    probs = probs + 1e-10
    probs = probs / numpy.sum(probs)
    perplexity = numpy.exp(-numpy.sum(probs * numpy.log(probs)))
    return perplexity

def NeuralCompressor(enc,dec,vq_layer):
    encoded_layers = enc.predict(xtest, batch_size=NumImagesToShow)

    z_e = tf.convert_to_tensor(encoded_layers, dtype=tf.float32)
    z_q, indices = vq_layer(z_e)
    indices_np = tf.cast(indices, tf.int32).numpy()

    all_indices = indices_np.reshape(-1)
    perplexity = compute_perplexity(all_indices, codebook_size)
    print(f"Codebook perplexity: {perplexity:.2f} (max possible: {codebook_size})")

    bpp = numpy.zeros(NumImagesToShow, numpy.float16, 'C')
    recon_imgs = numpy.zeros((NumImagesToShow, w, h, 3), numpy.float32, 'C')

    for k in range(num_codebooks):
        pk = compute_perplexity(indices_np[:, k, :, :], codebook_size)
        print(f"Codebook {k}: perplexity={pk:.2f}")
    all_perp = compute_perplexity(indices_np.reshape(-1), codebook_size)
    print(f"Total perplexity across codebooks: {all_perp:.2f}")

    for i in range(NumImagesToShow):
        idx_stack = indices_np[i]
        if numpy.max(idx_stack) >= 256:
            raise ValueError("codebook_size must be <= 256 for uint8 entropy coder.")
        idx_u8 = idx_stack.astype(numpy.uint8)
        binfilename = 'image%i.bin' % i

        EntropyEncoder(binfilename, idx_u8, num_codebooks, 16, 16)
        bytesize = os.path.getsize(binfilename)
        bpp[i] = bytesize * 8 / (w * h)

        dec_idx = EntropyDecoder(binfilename, num_codebooks, 16, 16)
        dec_idx_tf = tf.convert_to_tensor(dec_idx, dtype=tf.int32)[tf.newaxis, ...]
        z_q_dec = vq_layer.decode_from_indices(dec_idx_tf)
        img = dec.predict(z_q_dec, batch_size=1)[0]
        recon_imgs[i] = img

    return bpp, recon_imgs
   

if __name__ == '__main__':
    xtest = LoadImagesFromFolder(testfolder)
    xtest = xtest / 255

    encoder, decoder, vq_layer = ImageCodecModel(trainfolder)
     
    bpp, decoded_imgsQ = NeuralCompressor(encoder, decoder, vq_layer)   

    for i in range(NumImagesToShow):
        title=''
        plt.subplot(3, NumImagesToShow, i + 1).set_title(title, fontsize=10)
        if i==0:
            plt.subplot(3, NumImagesToShow, i + 1).text(-50, 64, 'RAW')
        plt.imshow(xtest[i, :, :, :], interpolation='nearest')
        plt.axis(False)
    for i in range(NumImagesToShow):
        psnr = ssim(xtest[i, :, :, 0], decoded_imgsQ[i, :, :, 0],data_range=1.0)
        psnr = psnr + ssim(xtest[i, :, :, 1], decoded_imgsQ[i, :, :, 1],data_range=1.0)
        psnr = psnr + ssim(xtest[i, :, :, 2], decoded_imgsQ[i, :, :, 2],data_range=1.0)
        psnr=psnr/3.0

        title = 'Q=%2.2f bpp=%2.2f' % (psnr, bpp[i])
        plt.subplot(3, NumImagesToShow, NumImagesToShow + i + 1).set_title(title, fontsize=10)
        if i==0:
            plt.subplot(3, NumImagesToShow, NumImagesToShow + i + 1).text(-50, 64, 'VQ-VAE')        
        plt.imshow(decoded_imgsQ[i, :, :, :], interpolation='nearest')
        plt.axis(False)

    for i in range(NumImagesToShow):
        JPEGQP,JPEGrealbpp, JPEGrealpsnr = JPEGRDSingleImage(xtest[i, :, :, :], bpp[i], i)
        JPEGfilename = 'image%i.jpeg' % i
        JPEGimage = Image.open(JPEGfilename)
        title = 'Q=%2.2f bpp=%2.2f' % (JPEGrealpsnr, JPEGrealbpp)
        plt.subplot(3, NumImagesToShow, 2*NumImagesToShow + i + 1).set_title(title, fontsize=10)
        if i==0:
            plt.subplot(3, NumImagesToShow, 2*NumImagesToShow + i + 1).text(-50, 64, 'JPEG')
        plt.imshow(JPEGimage, interpolation='nearest')
        plt.axis(False)

    plt.show()