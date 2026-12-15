use rand::{RngExt, SeedableRng, rngs::StdRng};

#[derive(Debug, PartialEq, Clone)]
pub struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
    strides: Vec<usize>,
}

impl Tensor {
    pub fn zeros(shape: Vec<usize>) -> Self {
        let strides = Self::calculate_strides(&shape);

        Tensor {
            data: vec![0.0; shape.iter().product()],
            shape,
            strides,
        }
    }

    /// currently not actual he initialization
    pub fn he_init(shape: Vec<usize>, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let limit: f32 = 0.5;
        let product: usize = shape.iter().product();
        let data: Vec<f32> = (0..product)
            .map(|_| rng.random_range(-limit..limit))
            .collect();
        let strides = Self::calculate_strides(&shape);

        Self {
            data,
            shape,
            strides,
        }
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

    /// will probably crash if `index` parameter is longer than `self.shape`
    pub fn get(&self, index: &[usize]) -> f32 {
        let internal_index = self.calculate_internal_index(index);
        self.data[internal_index]
    }

    pub fn set(&mut self, index: &[usize], value: f32) {
        let internal_index = self.calculate_internal_index(index);
        self.data[internal_index] = value;
    }

    fn calculate_internal_index(&self, index: &[usize]) -> usize {
        index
            .iter()
            .enumerate()
            .map(|(i, val)| self.strides[i] * val)
            .sum()
    }

    pub fn get_shape(&self) -> &[usize] {
        &self.shape
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calculate_internal_index_test0() {
        let tensor = Tensor::zeros(vec![1, 2, 3, 4, 5]);
        let internal_intex = tensor.calculate_internal_index(&[0, 0, 0, 0, 0]);
        assert_eq!(internal_intex, 0);
    }

    #[test]
    fn calculate_internal_index_test1() {
        let tensor = Tensor::zeros(vec![4, 3, 2, 2]);
        let internal_intex = tensor.calculate_internal_index(&[2, 1, 0, 1]);
        assert_eq!(internal_intex, 30);
    }

    #[test]
    fn calculate_internal_index_test2() {
        let tensor = Tensor::zeros(vec![2, 3]);
        let internal_intex = tensor.calculate_internal_index(&[1, 1]);
        assert_eq!(internal_intex, 3);
    }

    #[test]
    fn calculate_internal_index_test3() {
        let tensor = Tensor::zeros(vec![5, 7]);
        let internal_intex = tensor.calculate_internal_index(&[0, 1]);
        assert_eq!(internal_intex, 5);
    }

    #[test]
    fn calculate_internal_index_test4() {
        let tensor = Tensor::zeros(vec![5, 4, 3]);
        let internal_intex = tensor.calculate_internal_index(&[0, 1, 2]);
        assert_eq!(internal_intex, 45);
    }
}
