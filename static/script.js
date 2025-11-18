// Validación del formulario
document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('wineForm');
    
    form.addEventListener('submit', function(e) {
        let isValid = true;
        const inputs = form.querySelectorAll('input[type="number"]');
        
        inputs.forEach(input => {
            if (!input.value || isNaN(input.value)) {
                isValid = false;
                input.style.borderColor = 'red';
            } else {
                input.style.borderColor = '';
            }
        });
        
        if (!isValid) {
            e.preventDefault();
            alert('Por favor, completa todos los campos con valores válidos.');
        }
    });
    
    // Agregar tooltips informativos
    const tooltips = {
        'fixed_acidity': 'Ácidos fijos que contribuyen a la acidez del vino',
        'volatile_acidity': 'Ácidos que pueden causar sabor a vinagre en altas concentraciones',
        'alcohol': 'Porcentaje de alcohol en el vino'
    };
    
    // Agregar tooltips a los campos
    Object.keys(tooltips).forEach(fieldId => {
        const input = document.getElementById(fieldId);
        if (input) {
            input.title = tooltips[fieldId];
        }
    });
});