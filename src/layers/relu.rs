use crate::{layers::Layer, tensor::Tensor};

pub struct ReLU {
    cloned_output: Option<Tensor>,
}

impl ReLU {
    pub fn new() -> Self {
        ReLU {
            cloned_output: None,
        }
    }
}

impl Layer for ReLU {
    fn forward(&mut self, mut tensor: Tensor) -> Tensor {
        let shape = tensor.get_shape();

        let width = shape[0];
        let height = shape[1];
        let channels = shape[2];

        for c in 0..channels {
            for x in 0..width {
                for y in 0..height {
                    if tensor.get(&[x, y, c]) < 0.0 {
                        tensor.set(&[x, y, c], 0.0);
                    }
                }
            }
        }

        self.cloned_output = Some(tensor.clone());
        tensor
    }

    fn backward(&mut self, mut gradient: Tensor) -> Tensor {
        let cloned_output = self
            .cloned_output
            .as_ref()
            .expect("backward called before forward");

        let shape = gradient.get_shape();
        let width = shape[0];
        let height = shape[1];
        let channels = shape[2];

        for c in 0..channels {
            for y in 0..height {
                for x in 0..width {
                    if cloned_output.get(&[x, y, c]) <= 0.0 {
                        gradient.set(&[x, y, c], 0.0);
                    }
                }
            }
        }

        gradient
    }

    fn update(&mut self, _learning_rate: f32) {
        // do nothing
    }
}
