import os
import math
import numpy as np
from PIL import Image
import imghdr
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.utils import register_keras_serializable
from skimage.metrics import structural_similarity as ssim
from matplotlib import pyplot as plt
import json
import csv

from EntropyCodec import HiddenLayersEncoder, HiddenLayersDecoder

w, h = 128, 128
testfolder = './test/'


def load_images_from_folder(foldername):
    dir_list = os.listdir(foldername)
    paths = []
    for name in dir_list:
        fullname = os.path.join(foldername, name)
        filetype = imghdr.what(fullname)
        if filetype is None:
            continue
        paths.append(fullname)
    x = np.zeros([len(paths), w, h, 3], dtype=np.float32)
    for i, fullname in enumerate(paths):
        image = Image.open(fullname).convert('RGB')
        if image.size != (w, h):
            image = image.resize((w, h), Image.BILINEAR)
        I = np.array(image.getdata()).reshape(image.size[1], image.size[0], 3)  # (H,W,3)
        x[i] = I
    return x

def ssim_rgb01(a, b):
    s = 0.0
    for c in range(3):
        s += ssim(a[:, :, c], b[:, :, c], data_range=1.0)
    return s / 3.0

def entropy_encode(filename, enclayers, size_z, size_h, size_w):
    arr = enclayers
    if arr.ndim == 2:
        tmp = np.zeros((1, size_h, size_w), np.uint8, order='C')
        tmp[0] = arr
        arr = tmp
    else:
        arr = arr.astype(np.uint8, copy=False)
    maxbinsize = size_h * size_w * size_z
    bitstream = np.zeros(maxbinsize, np.uint8, order='C')
    stream_size = np.zeros(1, np.int32, order='C')
    HiddenLayersEncoder(arr, size_w, size_h, size_z, bitstream, stream_size)
    with open(filename, 'wb') as fp:
        out = bitstream[0:stream_size[0]]
        out.astype('uint8').tofile(fp)
    return stream_size[0]

def entropy_decode(filename, size_z, size_h, size_w):
    with open(filename, 'rb') as fp:
        bitstream = fp.read()
    bitstream = np.frombuffer(bitstream, dtype=np.uint8)
    declayers = np.zeros((size_z, size_h, size_w), np.uint8, order='C')
    frame_offset = np.zeros(1, np.int32, order='C')
    frame_offset[0] = 0
    HiddenLayersDecoder(declayers, size_w, size_h, size_z, bitstream, frame_offset)
    return declayers

def jpeg_match_bpp_single(x01, target_bpp, tmpname='tmp_jpeg.jpg'):
    X = (np.clip(x01, 0, 1) * 255).astype('uint8')
    image = Image.fromarray(X, 'RGB')
    width, height = image.size
    best = (1e9, 0, 0)
    for Q in range(101):
        image.save(tmpname, "JPEG", quality=Q)
        bytesize = os.path.getsize(tmpname)
        bpp = bytesize * 8.0 / (width * height)
        err = abs(bpp - target_bpp)
        if err < best[0]:
            best = (err, bpp, Q)

    image.save(tmpname, "JPEG", quality=best[2])
    jpeg_img = Image.open(tmpname).convert('RGB')
    Y = np.array(jpeg_img.getdata()).reshape(height, width, 3).astype(np.float32) / 255.0
    q = 0.0
    for c in range(3):
        q += ssim(X[:, :, c].astype(np.float32)/255.0, Y[:, :, c], data_range=1.0)
    q /= 3.0
    return best[1], q 


def compress_ae2(encoder, decoder, xtest01, b):
    z = encoder.predict(xtest01, batch_size=min(32, len(xtest01)))
    n = z.shape[0]
    max_per = np.max(z.reshape(n, -1), axis=1)
    max_per[max_per == 0] = 1.0
    z_n = z / max_per[:, None, None, None]
    zq_int = np.clip(z_n, 0.0, 0.9999999)
    zq_int = (zq_int * (2 ** b)).astype(np.int32)
    bpps = np.zeros(n, dtype=np.float32)
    dec_layers = np.zeros((n, 16, 16, 16), dtype=np.uint8)
    for i in range(n):
        binfile = f'ae2_img{i}_b{b}.bin'
        size_bytes = entropy_encode(binfile, zq_int[i], 16, 16, 16)
        bpps[i] = (size_bytes * 8.0) / (w * h)
        dec_i = entropy_decode(binfile, 16, 16, 16)
        dec_layers[i] = dec_i
    shift = 1.0 / (2 ** (b + 1))
    dec_layers_f = dec_layers.astype(np.float32) / (2 ** b)
    dec_layers_f = dec_layers_f + shift
    zq_f = dec_layers_f * max_per[:, None, None, None]
    rec = decoder.predict(zq_f, batch_size=min(32, n))
    ssims = np.zeros(n, dtype=np.float32)
    for i in range(n):
        ssims[i] = ssim_rgb01(xtest01[i], rec[i])
    return bpps, ssims, rec

@register_keras_serializable(package='custom', name='VectorQuantizerEMA')
class VectorQuantizerEMA(keras.layers.Layer):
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




@register_keras_serializable(package='custom', name='MultiVectorQuantizerEMA')
class MultiVectorQuantizerEMA(keras.layers.Layer):
    def __init__(self, num_codebooks, num_embeddings, embedding_dim, decay=0.99, epsilon=1e-5, beta=0.25, revive_threshold=1.0, **kwargs):
        super().__init__(**kwargs)
        self.num_codebooks = num_codebooks
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.decay = decay
        self.epsilon = epsilon
        self.beta = beta
        self.revive_threshold = revive_threshold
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
        return z_q_sum, indices

    def decode_from_indices(self, indices):
        idx = tf.convert_to_tensor(indices, dtype=tf.int32)
        if len(idx.shape) == 3:
            idx = idx[tf.newaxis, ...]
        K = idx.shape[1]
        z_sum = None
        for i in range(K):
            z_i = self.vqs[i].decode_from_indices(idx[:, i, :, :])
            z_sum = z_i if z_sum is None else z_sum + z_i
        return z_sum





def compress_vqvae(encoder_vq, decoder_vq, vq_layer, xtest01):
    z = encoder_vq.predict(xtest01, batch_size=min(32, len(xtest01)))
    z_e = tf.convert_to_tensor(z, dtype=tf.float32)
    z_q, indices = vq_layer(z_e, training=False)

    indices_np = tf.cast(indices, tf.int32).numpy()
    n = indices_np.shape[0]
    bpps = np.zeros(n, dtype=np.float32)
    rec = np.zeros_like(xtest01, dtype=np.float32)

    for i in range(n):
        idx = indices_np[i]
        if idx.ndim == 2:
            encl = idx.astype(np.uint8)[None, :, :]
            K = 1
        elif idx.ndim == 3:
            encl = idx.astype(np.uint8)
            K = idx.shape[0]
        else:
            raise ValueError("Unexpected indices shape")

        if np.max(encl) >= 256:
            raise ValueError("codebook_size must be <= 256 for uint8 entropy coder.")

        binfile = f'vqvae_img{i}.bin'
        size_bytes = entropy_encode(binfile, encl, K, 16, 16)
        bpps[i] = (size_bytes * 8.0) / (w * h)

        dec_idx = entropy_decode(binfile, K, 16, 16)
        if K == 1:
            dec_idx_tf = tf.convert_to_tensor(dec_idx[0], dtype=tf.int32)[tf.newaxis, ...]
            zq_dec = vq_layer.decode_from_indices(dec_idx_tf)
        else:
            dec_idx_tf = tf.convert_to_tensor(dec_idx, dtype=tf.int32)[tf.newaxis, ...]
            zq_dec = vq_layer.decode_from_indices(dec_idx_tf)

        img = decoder_vq.predict(zq_dec, batch_size=1)[0]
        rec[i] = img

    ssims = np.zeros(n, dtype=np.float32)
    for i in range(n):
        ssims[i] = ssim_rgb01(xtest01[i], rec[i])
    return bpps, ssims, rec

def main():
    xtest = load_images_from_folder(testfolder).astype(np.float32) / 255.0

    os.makedirs('results', exist_ok=True)
    os.makedirs('results/images', exist_ok=True)

    enc_ae2 = keras.models.load_model('encoder2.keras', safe_mode=False)
    dec_ae2 = keras.models.load_model('decoder2.keras', safe_mode=False)

    if os.path.exists('encoder_vq.keras') and os.path.exists('decoder_vq.keras') and os.path.exists('autoencoder_vq.keras'):
        enc_vq = keras.models.load_model('encoder_vq.keras', safe_mode=False)
        dec_vq = keras.models.load_model('decoder_vq.keras', safe_mode=False)
        auto_vq = keras.models.load_model(
            'autoencoder_vq.keras',
            custom_objects={'VectorQuantizerEMA': VectorQuantizerEMA,
                            'MultiVectorQuantizerEMA': MultiVectorQuantizerEMA},
            compile=False,
            safe_mode=False
        )
        try:
            vq_layer = auto_vq.get_layer('vector_quantizer')
        except:
            vq_layer = next(l for l in auto_vq.layers if hasattr(l, 'decode_from_indices'))
    else:
        vq_layer = None
        enc_vq = None
        dec_vq = None

    all_metrics = {
        'ae2': [],
        'jpeg': [],
        'vq_vae': []
    }

    b_list = [2, 3, 4, 5]
    ae_bpps_avg, ae_ssims_avg = [], []
    jpeg_bpps_avg, jpeg_ssims_avg = [], []

    for b in b_list:
        bpps, ssims, rec = compress_ae2(enc_ae2, dec_ae2, xtest, b)
        ae_bpps_avg.append(float(np.mean(bpps)))
        ae_ssims_avg.append(float(np.mean(ssims)))
        
        for i in range(len(xtest)):
            all_metrics['ae2'].append({
                'image_id': i,
                'b': b,
                'bpp': float(bpps[i]),
                'ssim': float(ssims[i])
            })
            img_save = (np.clip(rec[i], 0, 1) * 255).astype('uint8')
            Image.fromarray(img_save).save(f'results/images/ae2_img{i}_b{b}.png')

        bpps_j, ssims_j = [], []
        for i in range(len(xtest)):
            bj, qj = jpeg_match_bpp_single(xtest[i], bpps[i], tmpname=f'tmp_jpeg_{i}.jpg')
            bpps_j.append(bj)
            ssims_j.append(qj)
            all_metrics['jpeg'].append({
                'image_id': i,
                'target_b': b,
                'bpp': float(bj),
                'ssim': float(qj)
            })
            jpeg_img = Image.open(f'tmp_jpeg_{i}.jpg')
            jpeg_img.save(f'results/images/jpeg_img{i}_b{b}.png')
        jpeg_bpps_avg.append(float(np.mean(bpps_j)))
        jpeg_ssims_avg.append(float(np.mean(ssims_j)))

    vq_points = []
    if vq_layer is not None:
        bpps_vq, ssims_vq, rec_vq = compress_vqvae(enc_vq, dec_vq, vq_layer, xtest)
        vq_points.append((float(np.mean(bpps_vq)), float(np.mean(ssims_vq))))
        
        for i in range(len(xtest)):
            all_metrics['vq_vae'].append({
                'image_id': i,
                'bpp': float(bpps_vq[i]),
                'ssim': float(ssims_vq[i])
            })
            img_save = (np.clip(rec_vq[i], 0, 1) * 255).astype('uint8')
            Image.fromarray(img_save).save(f'results/images/vqvae_img{i}.png')

    for i in range(len(xtest)):
        img_save = (np.clip(xtest[i], 0, 1) * 255).astype('uint8')
        Image.fromarray(img_save).save(f'results/images/raw_img{i}.png')

    with open('results/metrics.json', 'w') as f:
        json.dump(all_metrics, f, indent=2)

    with open('results/metrics_ae2.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['image_id', 'b', 'bpp', 'ssim'])
        writer.writeheader()
        writer.writerows(all_metrics['ae2'])

    with open('results/metrics_jpeg.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['image_id', 'target_b', 'bpp', 'ssim'])
        writer.writeheader()
        writer.writerows(all_metrics['jpeg'])

    if all_metrics['vq_vae']:
        with open('results/metrics_vqvae.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['image_id', 'bpp', 'ssim'])
            writer.writeheader()
            writer.writerows(all_metrics['vq_vae'])

    summary = {
        'ae2': [{'b': b_list[i], 'avg_bpp': ae_bpps_avg[i], 'avg_ssim': ae_ssims_avg[i]} for i in range(len(b_list))],
        'jpeg': [{'target_b': b_list[i], 'avg_bpp': jpeg_bpps_avg[i], 'avg_ssim': jpeg_ssims_avg[i]} for i in range(len(b_list))],
        'vq_vae': [{'avg_bpp': p[0], 'avg_ssim': p[1]} for p in vq_points]
    }
    with open('results/summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    plt.figure(figsize=(7,5))
    plt.plot(ae_bpps_avg, ae_ssims_avg, '-o', label='AE2 (b=2..5)')
    plt.plot(jpeg_bpps_avg, jpeg_ssims_avg, '-s', label='JPEG (подбор под AE2 bpp)')
    if vq_points:
        vx = [p[0] for p in vq_points]
        vy = [p[1] for p in vq_points]
        plt.plot(vx, vy, 'r*', markersize=12, label='VQ-VAE')
    plt.xlabel('bpp')
    plt.ylabel('SSIM (средний по тесту)')
    plt.title('RD-кривые: SSIM vs bpp')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('results/rd_curve.png', dpi=150, bbox_inches='tight')
    plt.show()


    NumImagesToShow = min(5, len(xtest))

    bpps_ae2_b2, ssims_ae2_b2, rec_ae2_b2 = compress_ae2(enc_ae2, dec_ae2, xtest[:NumImagesToShow], b=2)

    rec_jpeg = np.zeros_like(rec_ae2_b2)
    for i in range(NumImagesToShow):
        _, _ = jpeg_match_bpp_single(xtest[i], bpps_ae2_b2[i], tmpname=f'tmp_jpeg_show_{i}.jpg')
        jpeg_img = Image.open(f'tmp_jpeg_show_{i}.jpg').convert('RGB')
        rec_jpeg[i] = np.array(jpeg_img).astype(np.float32) / 255.0

    if vq_layer is not None:
        bpps_vq_s, ssims_vq_s, rec_vq_s = compress_vqvae(enc_vq, dec_vq, vq_layer, xtest[:NumImagesToShow])
    else:
        rec_vq_s = None

    rows = 4
    fig = plt.figure(figsize=(3*NumImagesToShow, 3*rows))
    for i in range(NumImagesToShow):
        ax = plt.subplot(rows, NumImagesToShow, i + 1)
        ax.set_title('', fontsize=10)
        if i == 0: 
            ax.text(-50, 64, 'RAW', fontsize=12, fontweight='bold')
        plt.imshow(xtest[i], interpolation='nearest')
        plt.axis('off')
    
    for i in range(NumImagesToShow):
        ax = plt.subplot(rows, NumImagesToShow, NumImagesToShow + i + 1)
        if rec_vq_s is not None:
            q = ssim_rgb01(xtest[i], rec_vq_s[i])
            title = f'Q={q:.3f} bpp={bpps_vq_s[i]:.2f}'
        else:
            title = ''
        ax.set_title(title, fontsize=10)
        if i == 0: 
            ax.text(-50, 64, 'VQ-VAE', fontsize=12, fontweight='bold', color='red')
        if rec_vq_s is not None:
            plt.imshow(np.clip(rec_vq_s[i], 0, 1), interpolation='nearest')
        else:
            plt.imshow(xtest[i], interpolation='nearest')
        plt.axis('off')
    
    for i in range(NumImagesToShow):
        q = ssim_rgb01(xtest[i], rec_ae2_b2[i])
        title = f'Q={q:.3f} bpp={bpps_ae2_b2[i]:.2f}'
        ax = plt.subplot(rows, NumImagesToShow, 2*NumImagesToShow + i + 1)
        ax.set_title(title, fontsize=10)
        if i == 0: 
            ax.text(-50, 64, 'AE2 (b=2)', fontsize=12, fontweight='bold', color='blue')
        plt.imshow(np.clip(rec_ae2_b2[i], 0, 1), interpolation='nearest')
        plt.axis('off')
    
    for i in range(NumImagesToShow):
        qj = ssim_rgb01(xtest[i], rec_jpeg[i])
        title = f'Q={qj:.3f}'
        ax = plt.subplot(rows, NumImagesToShow, 3*NumImagesToShow + i + 1)
        ax.set_title(title, fontsize=10)
        if i == 0: 
            ax.text(-50, 64, 'JPEG', fontsize=12, fontweight='bold', color='green')
        plt.imshow(np.clip(rec_jpeg[i], 0, 1), interpolation='nearest')
        plt.axis('off')

    plt.tight_layout()
    plt.savefig('results/comparison_showcase.png', dpi=150, bbox_inches='tight')
    plt.show()
    

if __name__ == '__main__':
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except Exception as e:
            print("GPU memory growth setup failed:", e)
    main()