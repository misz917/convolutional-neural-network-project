use crate::{layers::Layer, tensor::Tensor};

pub struct Flatten {
    original_dimensions: Option<(usize, usize, usize)>,
}

impl Flatten {
    pub fn new() -> Self {
        Flatten {
            original_dimensions: None,
        }
    }
}

impl Layer for Flatten {
    fn forward(&mut self, mut tensor: Tensor) -> Tensor {
        self.original_dimensions = Some((
            tensor.get_shape()[0],
            tensor.get_shape()[1],
            tensor.get_shape()[2],
        ));

        tensor.set_shape(&[tensor.get_shape().iter().product()]);

        tensor
    }

    fn backward(&mut self, mut gradient: Tensor) -> Tensor {
        let (o_width, o_height, o_channels) = self
            .original_dimensions
            .expect("backward called before forward");
        let (g_width, g_height, g_channels) = gradient.dimensions();

        assert_eq!(
            o_width * o_height * o_channels,
            g_width * g_height * g_channels
        );

        let original_shape = if let Some(od) = self.original_dimensions {
            [od.0, od.1, od.2]
        } else {
            panic!();
        };
        gradient.set_shape(&original_shape);

        gradient
    }

    fn update(&mut self, _learning_rate: f32) {
        // do nothing
    }
}
