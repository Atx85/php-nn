<?php

define ('ESC', "\033");
define ('ANSI_RED', ESC."[31m");
define ('ANSI_GREEN', ESC."[32m");
define ('ANSI_CLOSE', ESC."[0m");

class NN {
  public Matrix $in, $out;
  public Array $hidden, $weights, $biases;

  public function __construct(Matrix $_in, $_ArrHidden, Matrix $_out) {
    $this->in = $_in;
    $this->hidden = $_ArrHidden;
    $this->out = $_out;
    
    // Initialize hidden layers' random weights and biases
    if (is_array($_ArrHidden)) {
      foreach ($_ArrHidden as $count) {
        $this->hidden[] = Matrix::random($count, 1);
      }
    }
  }

  public function setBiases ($arrBiases) {
    $this->biases = $arrBiases;  // Save biases
  } 

  public function setWeights ($arrWeights) {
    $this->weights = $arrWeights;  // Save weights
  }

  // Activation function: ReLU (Rectified Linear Unit)
  public static function relu($x) {
    return max(0, $x);
  }

  // Sigmoid activation function
  public static function sigmoid($x) {
    return 1 / (1 + exp(-$x));
  }

  // Derivative of Sigmoid for backpropagation (not used yet)
  public static function sigmoidDerivative($x) {
    return $x * (1 - $x);
  }

  // Feed-forward method to compute the output of the network
  public function feedForward() {
    $layerInput = $this->in;

    // Compute output of hidden layers
    $hiddenLayerOutput = [];
    foreach ($this->hidden as $index => $layer) {
      $weights = $this->weights[$index]; // Get weights for the hidden layer
      $bias = $this->biases[$index];    // Get bias for the hidden layer

      // Matrix multiplication (input * weights) + bias
      $output = $layerInput->dot($weights)->add($bias);  
      
      // Apply ReLU activation function for hidden layers
      $hiddenLayerOutput[$index] = $output->applyFunction('relu');
    }

    // Final output layer (apply Sigmoid activation)
    $finalOutput = $hiddenLayerOutput[count($hiddenLayerOutput) - 1]
      ->dot($this->weights[count($this->weights) - 1])
      ->add($this->biases[count($this->biases) - 1]);
    $finalOutput = $finalOutput->applyFunction('sigmoid');  // Apply Sigmoid activation function

    return $finalOutput;
  }
}

function _assert($stmt, $desc) {
  if (!$stmt) {
    echo $desc . ANSI_RED . 'failed' . ANSI_CLOSE . "\n";
    return;
  }
  echo $desc . ANSI_GREEN . 'passed' . ANSI_CLOSE . "\n";
}

function assert_matrix_eq($m1, $m2, $desc) {
  _assert(json_encode($m1->value) === json_encode($m2->value), "[assert_matrix_eq] " .  $desc); 
}

class Matrix {
  public $value;
  private $toStringFn = 'printValue';

  public function __construct ($w, $h) {
    $row = array_fill(0, $w, 0);
    $this->value = array_fill(0, $h, $row);
  }

  public static function random ($w, $h) {
    $m = new Matrix($w, $h);
    for ($i = 0; $i < $h; $i++) {
      for ($j = 0; $j < $w; $j++) {
         $m->value[$i][$j] = (rand(1, 999999) / 1000000);
      }
    }
    return $m;
  }

  public static function fromArray($arr) {
    $new = new Matrix(0, 0);
    $new->value = $arr;
    return $new;
  }

  public function __toString() {
    $method = $this->toStringFn;
    $res = $this->$method();
    $this->toStringFn = 'printValue';
    return $res;
  }

  private function printValue() {
    $v = $this->value;
    $res = '';
    for ($i = 0; $i < count($v); $i++) {
      $res .=  implode(' ', $v[$i]) . "\n";
    }
    return $res;
  }

  public function dot(Matrix $m) {
    $v = $this->value;
    $w = $m->value;
    $dest = new Matrix(count($w[0]), count($v));
    $height = count($dest->value);
    $width = count($dest->value[0]);
    
    for ($i = 0; $i < $height; $i++) {
      for ($j = 0; $j < $width; $j++) {
        $sum = 0;
        for ($k = 0; $k < count($w); $k++) {
          $sum += $v[$i][$k] * $w[$k][$j];
        }
        $dest->value[$i][$j] = $sum;
      }
    } 
    return $dest;
  }

  public function add(Matrix $m) {
    $v = $this->value;
    $w = $m->value;
    $dest = new Matrix(count($v[0]), count($v));
    
    for ($i = 0; $i < count($v); $i++) {
      for ($j = 0; $j < count($v[0]); $j++) {
        $dest->value[$i][$j] = $v[$i][$j] + $w[$i][$j];
      }
    }
    return $dest;
  }

  // Apply an activation function to every element in the matrix
  public function applyFunction($functionName) {
    $v = $this->value;
    $height = count($v);
    $width = count($v[0]);

    for ($i = 0; $i < $height; $i++) {
      for ($j = 0; $j < $width; $j++) {
        $this->value[$i][$j] = call_user_func([Matrix::class, $functionName], $this->value[$i][$j]);
      }
    }
    return $this;
  }
}

// Example usage
$a = Matrix::fromArray([
  [2, 2],
  [0, 3],
  [0, 4]
]);

$b = Matrix::fromArray([
  [2, 1, 2],
  [3, 2, 4]
]);

$expected = Matrix::fromArray([
  [10, 6, 12],
  [9, 6, 12],
  [12, 8, 16]
]);

$res = $a->dot($b);
assert_matrix_eq($res, $expected, "Matrix multiplication: ");

$nn = new NN(
  Matrix::fromArray([[1, 2]]),  // Example input (1x2)
  [2],  // 1 hidden layer with 2 neurons
  new Matrix(1, 1)  // 1 output
);

$nn->setWeights([
  Matrix::fromArray([ [0.5, 0.1], [0.4, 0.2] ]), // Input to hidden layer weights
  Matrix::fromArray([ [0.7], [0.6] ])  // Hidden to output layer weights
]);

$nn->setBiases([
  Matrix::fromArray([ [0.1], [0.1] ]), // Hidden layer biases
  Matrix::fromArray([ [0.2] ])          // Output layer bias
]);

// Feed forward through the network
$output = $nn->feedForward();
echo "Output:\n" . $output . "\n";
echo "Memory Usage: " . memory_get_peak_usage() . " bytes\n";


