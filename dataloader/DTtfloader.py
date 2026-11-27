import tensorflow as tf
import glob
import torch
import os

repo_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class Ali_CCPLoader(object):
    def __init__(self, tfrecord_path):
        self.SAMPLES = 1
        self.FIELDS = 18
        self.tfrecord_path = tfrecord_path
        self.description = {
            "feature": tf.io.FixedLenFeature([self.FIELDS], tf.int64),
            "label1": tf.io.FixedLenFeature([self.SAMPLES], tf.float32),
            "label2": tf.io.FixedLenFeature([self.SAMPLES], tf.float32),
            "domain": tf.io.FixedLenFeature([self.SAMPLES], tf.int64),
        }
    def get_train_data(self, data_type, batch_size=1):
        @tf.autograph.experimental.do_not_convert
        def read_data(raw_rec):
            example = tf.io.parse_single_example(raw_rec, self.description)
            return example['feature'], example['label1'], example['label2'], example['domain']

        files = glob.glob(self.tfrecord_path + '/' + "{}*".format(data_type))
        #ds = tf.data.TFRecordDataset(files).map(read_data, num_parallel_calls=tf.data.experimental.AUTOTUNE). \
        #    shuffle(buffer_size=50000000, seed=2022).batch(batch_size).prefetch(tf.data.experimental.AUTOTUNE)
        ds = tf.data.TFRecordDataset(files).map(read_data, num_parallel_calls=tf.data.experimental.AUTOTUNE). \
            batch(batch_size).prefetch(tf.data.experimental.AUTOTUNE)
        data = []
        for x, y1, y2, d in ds:
            x = torch.from_numpy(x.numpy())
            y1 = torch.from_numpy(y1.numpy())
            y2 = torch.from_numpy(y2.numpy())
            d = torch.from_numpy(d.numpy())
            data.append([x, y1, y2, d])

        return data
        
    def get_data(self, data_type, batch_size=1):
        @tf.autograph.experimental.do_not_convert
        def read_data(raw_rec):
            example = tf.io.parse_single_example(raw_rec, self.description)
            return example['feature'], example['label1'], example['label2'], example['domain']

        files = glob.glob(self.tfrecord_path + '/' + "{}*".format(data_type))
        ds = tf.data.TFRecordDataset(files).map(read_data, num_parallel_calls=tf.data.experimental.AUTOTUNE). \
            batch(batch_size).prefetch(tf.data.experimental.AUTOTUNE)
        for x, y1, y2, d in ds:
            x = torch.from_numpy(x.numpy())
            y1 = torch.from_numpy(y1.numpy())
            y2 = torch.from_numpy(y2.numpy())
            d = torch.from_numpy(d.numpy())
            yield x, y1, y2, d
        
    def get_all_data(self, data_type, batch_size=1):
        @tf.autograph.experimental.do_not_convert
        def read_data(raw_rec):
            example = tf.io.parse_single_example(raw_rec, self.description)
            return example['feature'], example['label1'], example['label2'], example['domain']

        files = glob.glob(self.tfrecord_path + '/' + "{}*".format(data_type))
        ds = tf.data.TFRecordDataset(files).map(read_data, num_parallel_calls=tf.data.experimental.AUTOTUNE). \
            batch(batch_size).prefetch(tf.data.experimental.AUTOTUNE)
        data = []
        I = 0
        L1, L2, D = [], [], []
        for x, y1, y2, d in ds:
            x = torch.from_numpy(x.numpy())
            I += x.shape[0]
            y1 = torch.from_numpy(y1.numpy())
            L1 += y1.tolist()
            y2 = torch.from_numpy(y2.numpy())
            L2 += y2.tolist()
            d = torch.from_numpy(d.numpy())
            D += d.tolist()
            data.append([x, y1, y2, d])
        #print(I, L1, L2, L1/I, L2/I)
        L1, L2, D = torch.Tensor(L1), torch.Tensor(L2), torch.Tensor(D)
        print(L1.shape[0], torch.sum(L1)/L1.shape[0], torch.sum(L2)/L2.shape[0])
        print(torch.sum(L1[D==0]), torch.sum(L1[D==1]), torch.sum(L1[D==2]))
        print(torch.sum(L2[D==0]), torch.sum(L2[D==1]), torch.sum(L2[D==2]))
        return data
        
class Kuairand_PureLoader(object):
    def __init__(self, tfrecord_path):
        self.SAMPLES = 1
        self.FIELDS = 89
        self.tfrecord_path = tfrecord_path
        self.description = {
            "feature": tf.io.FixedLenFeature([self.FIELDS], tf.int64),
            "label1": tf.io.FixedLenFeature([self.SAMPLES], tf.float32),
            "label2": tf.io.FixedLenFeature([self.SAMPLES], tf.float32),
            "domain": tf.io.FixedLenFeature([self.SAMPLES], tf.float32),
        }
    def get_train_data(self, data_type, batch_size=1):
        @tf.autograph.experimental.do_not_convert
        def read_data(raw_rec):
            example = tf.io.parse_single_example(raw_rec, self.description)
            return example['feature'], example['label1'], example['label2'], example['domain']

        files = glob.glob(self.tfrecord_path + '/' + "{}*".format(data_type))
        #ds = tf.data.TFRecordDataset(files).map(read_data, num_parallel_calls=tf.data.experimental.AUTOTUNE). \
        #    shuffle(buffer_size=50000000, seed=2022).batch(batch_size).prefetch(tf.data.experimental.AUTOTUNE)
        ds = tf.data.TFRecordDataset(files).map(read_data, num_parallel_calls=tf.data.experimental.AUTOTUNE). \
            batch(batch_size).prefetch(tf.data.experimental.AUTOTUNE)
        data = []
        for x, y1, y2, d in ds:
            x = torch.from_numpy(x.numpy())
            y1 = torch.from_numpy(y1.numpy())
            y2 = torch.from_numpy(y2.numpy())
            d = torch.from_numpy(d.numpy())
            data.append([x, y1, y2, d])

        return data
    def get_data(self, data_type, batch_size=1):
        @tf.autograph.experimental.do_not_convert
        def read_data(raw_rec):
            example = tf.io.parse_single_example(raw_rec, self.description)
            return example['feature'], example['label1'], example['label2'], example['domain']

        files = glob.glob(self.tfrecord_path + '/' + "{}*".format(data_type))
        ds = tf.data.TFRecordDataset(files).map(read_data, num_parallel_calls=tf.data.experimental.AUTOTUNE). \
            batch(batch_size).prefetch(tf.data.experimental.AUTOTUNE)
        for x, y1, y2, d in ds:
            x = torch.from_numpy(x.numpy())
            y1 = torch.from_numpy(y1.numpy())
            y2 = torch.from_numpy(y2.numpy())
            d = torch.from_numpy(d.numpy())
            yield x, y1, y2, d