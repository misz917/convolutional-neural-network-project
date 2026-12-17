use std::ops::Range;

use image::{DynamicImage, GenericImageView};
use rand::{RngExt, SeedableRng, rngs::StdRng};

#[derive(Debug, PartialEq, Clone)]
pub struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
    strides: Vec<usize>,
}

impl Tensor {
    const DEFAULT_SHAPE_PADDING_LEN: usize = 10;

    pub fn new(shape: &[usize], data: Vec<f32>) -> Self {
        assert_eq!(data.len(), shape.iter().product());

        let mut shape = shape.to_owned();
        shape = Self::extend_shape(shape, Self::DEFAULT_SHAPE_PADDING_LEN);
        let strides = Self::calculate_strides(&shape);

        Self {
            data,
            shape,
            strides,
        }
    }

    pub fn zeros(shape: &[usize]) -> Self {
        Self::new(shape, vec![0.0; shape.iter().product()])
    }

    /// currently not actual he initialization
    pub fn he_init(shape: &[usize], seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let limit: f32 = 0.5;
        let product: usize = shape.iter().product();
        let data: Vec<f32> = (0..product)
            .map(|_| rng.random_range(-limit..limit))
            .collect();

        Self::new(shape, data)
    }

    /// will probably crash if `index` parameter is longer than `self.shape`
    pub fn get(&self, index: &[usize]) -> f32 {
        let internal_index = self.calculate_internal_index(index);
        self.data[internal_index]
    }

    pub fn get_shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn get_data(&self) -> &[f32] {
        &self.data
    }

    pub fn set(&mut self, index: &[usize], value: f32) {
        let internal_index = self.calculate_internal_index(index);
        self.data[internal_index] = value;
    }

    pub fn set_shape(&mut self, new_shape: &[usize]) {
        let original_shape_product: usize = self.get_shape().iter().product();
        let new_shape_product: usize = new_shape.iter().product();
        assert_eq!(original_shape_product, new_shape_product);

        self.shape = new_shape.to_owned();
        self.recalculate_strides();
    }
}

impl Tensor {
    fn calculate_internal_index(&self, index: &[usize]) -> usize {
        index
            .iter()
            .enumerate()
            .map(|(i, val)| self.strides[i] * val)
            .sum()
    }

    fn calculate_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![0; shape.len()];
        let mut s = 1;
        for i in 0..shape.len() {
            strides[i] = s;
            s *= shape[i];
        }

        strides
    }

    fn recalculate_strides(&mut self) {
        self.strides = Self::calculate_strides(&self.shape);
    }

    /// extends self.shape to selected length with value 1, never shorten,
    /// to prevent out-of-bounds errors in a (probably) efficient way
    fn extend_shape(mut shape: Vec<usize>, new_len: usize) -> Vec<usize> {
        if shape.len() >= new_len {
            return shape;
        }

        shape.extend((0..new_len).map(|_| 1));
        shape
    }
}

impl From<&DynamicImage> for Tensor {
    fn from(value: &DynamicImage) -> Self {
        let (width, height) = value.dimensions();
        let rgb = value.to_rgb8();

        let mut tensor = Tensor::zeros(&[width as usize, height as usize, 3]);

        for x in 0..width {
            for y in 0..height {
                let pixel = rgb.get_pixel(x, y).0;

                for (channel, p) in pixel.iter().enumerate() {
                    tensor.set_xyz(
                        x.try_into().unwrap(),
                        y.try_into().unwrap(),
                        channel,
                        (*p as f32) / 255.0,
                    );
                }
            }
        }

        tensor
    }
}

/// legacy
impl Tensor {
    pub fn get_xyz(&self, x: usize, y: usize, c: usize) -> f32 {
        self.get(&[x, y, c])
    }

    pub fn set_xyz(&mut self, x: usize, y: usize, c: usize, value: f32) {
        self.set(&[x, y, c], value);
    }

    pub fn dimensions(&self) -> (usize, usize, usize) {
        (self.width(), self.height(), self.channels())
    }

    pub fn width(&self) -> usize {
        self.get_shape()[0]
    }

    pub fn height(&self) -> usize {
        if self.get_shape().len() > 1 {
            self.get_shape()[1]
        } else {
            return 1;
        }
    }

    pub fn channels(&self) -> usize {
        if self.get_shape().len() > 2 {
            self.get_shape()[2]
        } else {
            return 1;
        }
    }

    pub fn get_chunk(
        &self,
        center: (usize, usize),
        radius: usize,
        channel_range: Range<usize>,
    ) -> Option<Tensor> {
        let (this_width, this_height, this_channels) = self.dimensions();
        if center.0 >= this_width
            || center.1 >= this_height
            || channel_range.start >= this_channels
            || channel_range.end > this_channels
        {
            return None;
        }

        let r = radius as i32;
        let x = center.0 as i32;
        let y = center.1 as i32;
        let width = 1 + 2 * radius;

        let mut out = Self::zeros(&[width, width, channel_range.len()]);

        for (out_ch, ch) in channel_range.enumerate() {
            for w in (x - r)..=(x + r) {
                for h in (y - r)..=(y + r) {
                    let value: f32;
                    if w < 0 || h < 0 || w >= this_width as i32 || h >= this_height as i32 {
                        value = 0.0;
                    } else {
                        value = self.get_xyz(w as usize, h as usize, ch);
                    }

                    let local_x = (w - x + r) as usize;
                    let local_y = (h - y + r) as usize;
                    out.set_xyz(local_x, local_y, out_ch, value);
                }
            }
        }

        Some(out)
    }

    pub fn merge(&mut self, mut other: Tensor) {
        assert_eq!(self.shape[0..1], other.shape[0..1]);
        self.shape[2] += other.shape[2];
        self.data.append(&mut other.data);
    }

    pub fn add_chunk(&mut self, center: (usize, usize), chunk: &Tensor, scale: f32) {
        assert_eq!(chunk.channels(), self.channels());
        let r = (chunk.width() / 2) as i32;
        let width = self.width();
        let height = self.height();

        for ch in 0..self.channels() {
            for yi in 0..chunk.height() {
                for xi in 0..chunk.width() {
                    let x = center.0 as i32 + xi as i32 - r;
                    let y = center.1 as i32 + yi as i32 - r;
                    if x < 0 || y < 0 || x >= width as i32 || y >= height as i32 {
                        continue;
                    }

                    let (x, y) = (x as usize, y as usize);
                    let current = self.get(&[x, y, ch]);
                    let added = scale * chunk.get_xyz(xi, yi, ch);

                    self.set(&[x, y, ch], current + added);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calculate_internal_index_test0() {
        let tensor = Tensor::zeros(&[1, 2, 3, 4, 5]);
        let internal_intex = tensor.calculate_internal_index(&[0, 0, 0, 0, 0]);
        assert_eq!(internal_intex, 0);
    }

    #[test]
    fn calculate_internal_index_test1() {
        let tensor = Tensor::zeros(&[4, 3, 2, 2]);
        let internal_intex = tensor.calculate_internal_index(&[2, 1, 0, 1]);
        assert_eq!(internal_intex, 30);
    }

    #[test]
    fn calculate_internal_index_test2() {
        let tensor = Tensor::zeros(&[2, 3]);
        let internal_intex = tensor.calculate_internal_index(&[1, 1]);
        assert_eq!(internal_intex, 3);
    }

    #[test]
    fn calculate_internal_index_test3() {
        let tensor = Tensor::zeros(&[5, 7]);
        let internal_intex = tensor.calculate_internal_index(&[0, 1]);
        assert_eq!(internal_intex, 5);
    }

    #[test]
    fn calculate_internal_index_test4() {
        let tensor = Tensor::zeros(&[5, 4, 3]);
        let internal_intex = tensor.calculate_internal_index(&[0, 1, 2]);
        assert_eq!(internal_intex, 45);
    }
}
